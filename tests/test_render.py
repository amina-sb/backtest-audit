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
from backtest_audit.render import _path_bins, _rank_bins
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
    assert "square-root impact, Y = 1, gone by the next bar" in md
    assert "HAC Sharpe-ratio standard errors" not in md


def test_assumptions_name_the_impact_half_life(full_report):
    k = full_report.capacity
    rep = replace(full_report, capacity=replace(k, impact_half_life=2.5))
    assert "square-root impact, Y = 1, half-life 2.5 bars" in rep.to_markdown()
    assert "square-root impact, Y = 1, half-life 2.5 bars" in rep.to_html()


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
    assert set(figs) == {"Overfitting", "Execution timing", "Transaction costs", "Capacity"}
    for name in ("Execution timing", "Transaction costs", "Capacity"):
        assert figs[name].find(f"{{{SVG}}}title").text.startswith("Annualised")
        assert figs[name].find(f"{{{SVG}}}polyline") is not None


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


def test_capacity_chart_shades_the_impact_coefficient_range(full_report):
    svg = _figures(full_report.to_html())["Capacity"]
    assert "impact coefficients 0.667 to 1.5" in svg.find(f"{{{SVG}}}title").text
    (band,) = svg.findall(f"{{{SVG}}}polygon")
    (curve,) = svg.findall(f"{{{SVG}}}polyline")
    edge = [tuple(map(float, p.split(","))) for p in band.attrib["points"].split()]
    line = [tuple(map(float, p.split(","))) for p in curve.attrib["points"].split()]
    upper, lower = edge[: len(line)], edge[len(line) :][::-1]
    assert all(u[1] <= y <= b[1] for u, (_, y), b in zip(upper, line, lower, strict=True))
    assert upper[-1][1] < line[-1][1] < lower[-1][1]  # strictly apart where impact matters


def test_capacity_chart_has_no_band_without_impact_or_margin(full_report):
    no_margin = replace(full_report, thresholds=replace(full_report.thresholds, impact_margin=1.0))
    assert not _figures(no_margin.to_html())["Capacity"].findall(f"{{{SVG}}}polygon")
    rng = np.random.default_rng(2)
    ret = rng.normal(0.001, 0.01, size=500)
    pos = np.ones(500)
    pos[::7] = 0.0
    linear = audit_backtest(
        positions=pos, returns=ret, slippage=SlippageModel(fixed_bps=1.0), capital=1e6
    )
    assert not _figures(linear.to_html())["Capacity"].findall(f"{{{SVG}}}polygon")


def test_charts_are_html_only(full_report):
    assert "<svg" not in full_report.to_markdown()


def test_trials_alone_get_only_the_rank_chart():
    rng = np.random.default_rng(3)
    rep = audit_backtest(trials=rng.normal(0.0, 0.01, size=(500, 8)))
    page = rep.to_html()
    assert page.count("<svg") == 1 and "<polyline" not in page


@pytest.mark.parametrize("n_trials", [2, 5, 20, 24, 25, 101, 1_000])
def test_rank_bars_carry_the_pbo_exactly(n_trials):
    rng = np.random.default_rng(n_trials)
    ranks = rng.integers(1, n_trials + 1, size=5_000).astype(float)
    omega = ranks / (n_trials + 1)
    logits = np.log(omega / (1 - omega))
    edges, heights, below = _rank_bins(logits, n_trials)
    widths = np.round(np.diff(edges) * (n_trials + 1)).astype(int)  # ranks per bar
    shares = heights * widths
    assert math.isclose(shares.sum(), 1.0)
    assert math.isclose(shares[below].sum(), np.mean(logits <= 0), abs_tol=1e-12)
    assert widths.sum() == n_trials and len(heights) <= 25
    assert np.all(below[:-1] >= below[1:])  # lower side first, then upper


def test_rank_bars_are_single_ranks_for_small_families():
    edges, heights, _ = _rank_bins(np.log(np.array([1 / 4, 1 / 4, 1.0])), 4)  # ranks 1, 1, 2
    assert np.allclose(edges * 5, [0.5, 1.5, 2.5, 3.5, 4.5])
    assert np.allclose(heights, [2 / 3, 1 / 3, 0, 0])


def test_median_is_a_bar_edge_for_an_even_family():
    edges, _, below = _rank_bins(np.zeros(1), 100)
    assert 0.5 in edges.round(12) and below.sum() == len(below) // 2


@pytest.mark.parametrize("n_trials", [4, 5])
def test_tied_half_ranks_fall_on_the_pbo_side(n_trials):
    # average ranks from ties: the median itself (even N) and one either side of it
    mid = (n_trials + 1) / 2
    ranks = np.array([mid - 0.5, mid, mid + 0.5]) if n_trials % 2 else np.array([mid])
    omega = ranks / (n_trials + 1)
    logits = np.log(omega / (1 - omega))
    edges, heights, below = _rank_bins(logits, n_trials)
    shares = heights * np.round(np.diff(edges) * (n_trials + 1))
    assert math.isclose(shares[below].sum(), np.mean(logits <= 1e-12))


def test_overfitting_chart_shades_the_pbo(full_report):
    svg = _figures(full_report.to_html())["Overfitting"]
    pbo = full_report.overfitting.pbo.pbo
    assert _ref_labels(svg) == [f"PBO {pbo:.1%} at or below the median"]
    classes = [r.attrib["class"] for r in svg.iterfind(f"{{{SVG}}}rect")]
    assert "bar alt" in classes and "bar" in classes


@pytest.fixture(scope="module")
def cpcv_report():
    rng = np.random.default_rng(8)
    common = rng.normal(0.0, 0.01, size=(800, 1))
    drift = np.array([0.0012, 0.0009, -0.0011, 0.0007, 0.001, 0.0008, 0.0011])
    return audit_backtest(cpcv_paths=common + rng.normal(0.0, 0.003, size=(800, 7)) + drift)


def test_markdown_shows_the_cpcv_paths(cpcv_report):
    md = cpcv_report.to_markdown()
    assert "## Cross-validated model (CPCV):" in md
    assert f"| Ensemble PSR vs 0 | {cpcv_report.cpcv.psr:.3f} |" in md
    losing = int(np.sum(cpcv_report.cpcv.paths.sharpe < 0))
    assert losing == 1 and "| Losing paths | 1 of 7 |" in md
    assert "losing CPCV paths pass at none, fail > 30%" in md


def test_cpcv_thresholds_and_hac_only_appear_with_the_section(full_report, cpcv_report):
    assert "CPCV" not in full_report.to_markdown()
    m = cpcv_report.cpcv.paths.returns
    md = audit_backtest(cpcv_paths=m, standard_error="hac").to_markdown()
    assert "HAC Sharpe-ratio standard errors" in md
    assert "Ensemble Sharpe standard error, HAC (per period)" in md


def test_html_charts_the_cpcv_path_sharpe_ratios(cpcv_report):
    svg = _figures(cpcv_report.to_html())["Cross-validated model (CPCV)"]
    ensemble = cpcv_report.cpcv.sharpe * math.sqrt(252)
    assert _ref_labels(svg) == ["1 of 7 paths lose", f"ensemble {ensemble:.2f}"]
    classes = [r.attrib["class"] for r in svg.iterfind(f"{{{SVG}}}rect")]
    assert classes.count("bar alt") == 1


@pytest.mark.parametrize("seed", range(5))
def test_path_bars_split_at_zero_and_sum_to_one(seed):
    rng = np.random.default_rng(seed)
    sr = rng.normal(0.3, 0.6, size=int(rng.integers(3, 40)))
    edges, heights = _path_bins(sr, include=(0.0,))
    assert 0.0 in edges
    assert sum(heights) == pytest.approx(1.0)
    below = sum(h for h, hi in zip(heights, edges[1:], strict=True) if hi <= 0.0)
    assert below == pytest.approx(np.mean(sr < 0.0))


def test_path_bars_reach_far_reference_values_without_thousands_of_bars():
    sr = np.array([1.50, 1.51, 1.52, 1.53])
    edges, heights = _path_bins(sr, include=(0.0,))
    assert edges[0] <= 0.0 and edges[-1] >= 1.53
    assert len(heights) <= 40
    edges, heights = _path_bins(np.array([0.8]))
    assert len(heights) >= 1 and sum(heights) == pytest.approx(1.0)
