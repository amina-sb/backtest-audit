import html
import math
import re
from dataclasses import replace
from html.parser import HTMLParser

import numpy as np
import pytest

from backtest_audit import SlippageModel
from backtest_audit.bootstrap import SharpeInterval
from backtest_audit.overfitting import Check
from backtest_audit.report import Section, audit_backtest


@pytest.fixture(scope="module")
def full_report():
    rng = np.random.default_rng(1)
    trials = rng.normal(0.0, 0.01, size=(1_000, 20))
    trials[:, 0] += 0.001
    t, n = 1_000, 5
    vol = np.full(n, 0.02)
    ret = rng.normal(size=(t, n)) * vol
    pos = np.sign(rng.normal(size=(t, n))) / n
    prices = 50 * np.exp(np.cumsum(ret, axis=0))
    model = SlippageModel(fixed_bps=1.0, spread=0.0004, volatility=vol, dollar_volume=1e8)
    return audit_backtest(
        trials=trials,
        positions=pos,
        returns=ret,
        universe=prices,
        slippage=model,
        capital=1e7,
    )


def test_markdown_has_every_section_and_check(full_report):
    md = full_report.to_markdown()
    assert md.startswith(f"# Backtest audit: {full_report.grade.upper()}\n")
    for s in full_report.sections:
        assert f"## {s.title}: {s.grade.upper()}" in md
        for c in s.checks:
            assert f"| {c.name} | {c.grade.upper()} |" in md


def test_markdown_shows_the_oos_loss_probability(full_report):
    loss = full_report.overfitting.pbo.prob_oos_loss
    assert f"| OOS loss probability of the IS winner | {loss:.1%} |" in full_report.to_markdown()


def test_markdown_shows_the_hac_numbers(full_report):
    a = full_report.overfitting
    md = full_report.to_markdown()
    assert f"| {a.sharpe_se_iid:.4f} / {a.sharpe_se_hac:.4f} |" in md
    assert f"| DSR with the HAC error | {a.dsr_hac:.3f} |" in md
    assert "HAC / i.i.d. standard error warn > 1.2" in md


def test_markdown_tables_are_well_formed(full_report):
    md = full_report.to_markdown()
    blocks = re.findall(r"(?:^\|.*\|\n)+", md + "\n", flags=re.M)
    assert len(blocks) == 1 + 2 * len(full_report.sections)
    for block in blocks:
        rows = block.strip().split("\n")
        widths = {len(re.split(r"(?<!\\)\|", r)) for r in rows}
        assert len(widths) == 1, block
        assert re.fullmatch(r"\|( ---:? \|)+", rows[1])


def test_markdown_escapes_pipes(full_report):
    odd = Section("x", "X", (Check("c", 1.0, "pass", "a | b"),))
    rep = replace(full_report, sections=(odd,))
    assert "a \\| b" in rep.to_markdown()


def test_markdown_shows_the_interval_only_when_requested(full_report):
    assert "bootstrap interval" not in full_report.to_markdown()
    assert full_report.overfitting is not None
    audit = replace(full_report.overfitting, sharpe_interval=_interval())
    md = replace(full_report, overfitting=audit).to_markdown()
    lo, hi = 0.01 * math.sqrt(252), 0.05 * math.sqrt(252)
    expected = f"| Sharpe ratio, 95% studentized bootstrap interval (ann.) | {lo:.2f} to {hi:.2f} |"
    assert expected in md
    rows = [line for line in md.splitlines() if line.startswith("| Sharpe ratio")]
    assert rows[1] == expected  # right after the point estimate


def _interval():
    return SharpeInterval(0.03, 0.01, 0.05, 0.95, 0.01, 0.01, 4.0, 1000, "studentized")


def test_markdown_states_assumptions(full_report):
    md = full_report.to_markdown()
    assert "assumed one-way cost 5 bps" in md
    assert "deployed capital 10,000,000" in md
    assert "HAC Sharpe-ratio standard errors" not in md


def test_footer_states_the_shared_edge_threshold(full_report):
    assert "unless the IS winner loses OOS in <= 5%" in full_report.to_markdown()
    th = replace(
        full_report.thresholds,
        overfitting=replace(full_report.thresholds.overfitting, pbo_shared_edge_loss=None),
    )
    md = replace(full_report, thresholds=th).to_markdown()
    assert "PBO pass <= 0.2, fail >= 0.5; haircut" in md


class _Collector(HTMLParser):
    def __init__(self):
        super().__init__()
        self.stack: list[str] = []
        self.tags: list[str] = []
        self.attrs: list[tuple[str, str | None]] = []

    def handle_starttag(self, tag, attrs):
        self.tags.append(tag)
        self.attrs += attrs
        if tag not in {"meta", "br", "!doctype"}:
            self.stack.append(tag)

    def handle_endtag(self, tag):
        assert self.stack and self.stack[-1] == tag, (self.stack, tag)
        self.stack.pop()


def test_html_is_balanced_and_self_contained(full_report):
    page = full_report.to_html()
    parser = _Collector()
    parser.feed(page)
    assert parser.stack == []
    assert "script" not in parser.tags and "link" not in parser.tags
    assert not any(k in {"src", "href"} for k, _ in parser.attrs)
    assert page.count("<table>") == 1 + 2 * len(full_report.sections)


def test_html_marks_grades(full_report):
    page = full_report.to_html()
    g = full_report.grade
    assert f'<span class="grade {g}">{g.upper()}</span>' in page
    for s in full_report.sections:
        for c in s.checks:
            assert html.escape(c.detail) in page


def test_html_escapes_text(full_report):
    page = full_report.to_html(title="<b>alpha & beta</b>")
    assert "<b>" not in page
    assert "&lt;b&gt;alpha &amp; beta&lt;/b&gt;" in page
