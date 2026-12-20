import html
import math
import re
import xml.etree.ElementTree as ET
from dataclasses import replace
from html.parser import HTMLParser

import numpy as np
import pytest

from backtest_audit import SlippageModel
from backtest_audit.bootstrap import SharpeInterval
from backtest_audit.overfitting import Check
from backtest_audit.report import Section, audit_backtest

SVG = "http://www.w3.org/2000/svg"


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


def _figures(page: str) -> dict[str, ET.Element]:
    """Chart SVGs keyed by the section heading that precedes them."""
    out = {}
    for m in re.finditer(r"<h2>([^:<]+):.*?(?=<h2>|<footer>)", page, flags=re.S):
        svg = re.search(r"<figure>(<svg.*?</svg>)</figure>", m.group(0), flags=re.S)
        if svg:
            out[m.group(1)] = ET.fromstring(svg.group(1))
    return out


def _ref_labels(svg: ET.Element) -> list[str]:
    return [t.text for t in svg.iterfind(f"{{{SVG}}}text[@class='ref-label']")]


def test_html_charts_the_delay_cost_and_capacity_curves(full_report):
    figs = _figures(full_report.to_html())
    assert set(figs) == {"Execution timing", "Transaction costs", "Capacity"}
    for svg in figs.values():
        assert svg.find(f"{{{SVG}}}title").text.startswith("Annualised")
        assert svg.find(f"{{{SVG}}}polyline") is not None


def _cost_svg(report, break_even):
    costs = replace(report.costs, break_even_bps=break_even)
    return _figures(replace(report, costs=costs).to_html())["Transaction costs"]


def test_cost_chart_marks_the_assumed_and_break_even_costs(full_report):
    svg = _cost_svg(full_report, 26.9)
    assert _ref_labels(svg) == ["assumed 5 bps", "break-even 26.9 bps"]
    dots = svg.findall(f"{{{SVG}}}circle")
    assert len(dots) == len(full_report.costs.costs_bps)


def test_cost_chart_widens_to_a_break_even_just_past_the_grid(full_report):
    svg = _cost_svg(full_report, 80.0)
    assert "break-even 80.0 bps" in _ref_labels(svg)


@pytest.mark.parametrize("break_even", [0.0, 1_000.0, math.inf])
def test_cost_chart_leaves_out_a_zero_or_far_break_even(full_report, break_even):
    assert _ref_labels(_cost_svg(full_report, break_even)) == ["assumed 5 bps"]


def test_capacity_chart_marks_the_deployed_capital(full_report):
    svg = _figures(full_report.to_html())["Capacity"]
    assert "deployed 10M" in _ref_labels(svg)
    assert len(svg.findall(f"{{{SVG}}}circle")) == len(full_report.capacity.capitals)


def test_charts_are_html_only(full_report):
    assert "<svg" not in full_report.to_markdown()


def test_no_chart_without_curves():
    rng = np.random.default_rng(3)
    rep = audit_backtest(trials=rng.normal(0.0, 0.01, size=(500, 8)))
    assert "<svg" not in rep.to_html()
