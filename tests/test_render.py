import re
from dataclasses import replace

import numpy as np
import pytest

from backtest_audit import SlippageModel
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


def test_markdown_states_assumptions(full_report):
    md = full_report.to_markdown()
    assert "assumed one-way cost 5 bps" in md
    assert "deployed capital 10,000,000" in md
