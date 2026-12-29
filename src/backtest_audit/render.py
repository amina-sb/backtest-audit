"""Markdown and HTML renderers for :class:`~backtest_audit.report.AuditReport`.

Both renderers show the same content: the overall grade, one table of graded
checks per section, and the supporting table behind each section (Sharpe
ratio against delay, cost or capital). The HTML is a single self-contained
file with inline CSS and no scripts, so it can be attached to a pull request
or archived next to the backtest. It also draws the delay, cost and capacity
curves, the PBO rank distribution and the CPCV path Sharpe ratios as inline
SVG.
"""

from __future__ import annotations

import html
import math
from collections.abc import Sequence
from typing import TYPE_CHECKING, NamedTuple

import numpy as np

from backtest_audit._svg import Band, Series, VLine, bar_chart, line_chart, linear_ticks
from backtest_audit.stats import annualize_sharpe

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from backtest_audit.report import AuditReport, Section

__all__ = ["to_html", "to_markdown"]


class Table(NamedTuple):
    headers: Sequence[str]
    rows: list[Sequence[str]]
    numeric: frozenset[int] = frozenset()  # right-aligned columns


_FOOTER = (
    "Grades are conventions, not statistical guarantees. Thresholds: {th}. "
    "Timing and survivorship checks are heuristics and never grade worse than warn."
)


def _num(v: float) -> str:
    if math.isnan(v):
        return "n/a"
    if math.isinf(v):
        return "inf" if v > 0 else "-inf"
    if abs(v) >= 1000:
        return f"{v:,.0f}"
    return f"{v:.4g}"


def _check_table(section: Section) -> Table:
    rows: list[Sequence[str]] = [
        (c.name, c.grade.upper(), _num(c.value), c.detail) for c in section.checks
    ]
    return Table(("Check", "Grade", "Value", "Detail"), rows, frozenset({2}))


def _detail_table(report: AuditReport, key: str) -> Table | None:
    if key == "overfitting" and report.overfitting is not None:
        a = report.overfitting
        rows: list[Sequence[str]] = [
            ("Selected configuration", f"{a.selected} of {a.n_trials}"),
            ("Observations", str(a.n_obs)),
            ("Sharpe ratio (annualised)", f"{a.sharpe_annualized:.2f}"),
            ("PSR vs 0", f"{a.psr:.3f}"),
            (
                "Expected best Sharpe of unskilled trials (per period)",
                f"{a.dsr.expected_max_sharpe:.4f}",
            ),
            ("Haircut", f"{a.haircut:.1%}"),
        ]
        eff = a.effective_trials
        if eff is not None:
            kind = "long-run correlation" if eff.correlation == "long_run" else "correlation"
            aligned = f", aligned up to {eff.max_lag} bars" if eff.max_lag else ""
            label = f"Effective number of trials (mean {kind} {eff.mean_correlation:.2f}{aligned})"
            rows.insert(5, (label, f"{eff.n_effective:.1f} of {eff.n_trials}"))
        ci = a.sharpe_interval
        if ci is not None:
            lo, hi = (annualize_sharpe(v, a.periods_per_year) for v in (ci.lower, ci.upper))
            label = f"Sharpe ratio, {ci.confidence:.0%} {ci.method} bootstrap interval (ann.)"
            rows.insert(3, (label, f"{lo:.2f} to {hi:.2f}"))
        if not math.isnan(a.se_ratio):
            mtrl_hac = a.min_track_record_length_hac
            rows += [
                (
                    "Sharpe standard error, i.i.d. / HAC (per period)",
                    f"{a.sharpe_se_iid:.4f} / {a.sharpe_se_hac:.4f}",
                ),
                ("DSR with the HAC error", f"{a.dsr_hac:.3f}"),
                (
                    "Minimum track record with the HAC error",
                    "inf" if math.isinf(mtrl_hac) else f"{math.ceil(mtrl_hac):,}",
                ),
            ]
        if a.pbo is not None:
            rows.append(("OOS loss probability of the IS winner", f"{a.pbo.prob_oos_loss:.1%}"))
        return Table(("Quantity", "Value"), rows, frozenset({1}))
    if key == "cpcv" and report.cpcv is not None:
        cv = report.cpcv
        ann = math.sqrt(report.periods_per_year)
        sr = cv.paths.sharpe[np.isfinite(cv.paths.sharpe)] * ann
        kind = "HAC" if cv.standard_error == "hac" else "i.i.d."
        losing = int(np.sum(sr < 0.0))
        rows = [
            ("Paths", str(cv.paths.n_paths)),
            ("Ensemble Sharpe ratio (annualised)", f"{cv.sharpe * ann:.2f}"),
            (f"Ensemble Sharpe standard error, {kind} (per period)", f"{cv.sharpe_se:.4f}"),
            *(
                [("Nadeau-Bengio factor (applied when above 1)", f"{cv.correction_factor:.2f}")]
                if cv.correction == "nadeau_bengio"
                else []
            ),
            ("Ensemble PSR vs 0", f"{cv.psr:.3f}"),
            (
                "Path Sharpe ratio, mean +/- spread (annualised)",
                f"{cv.paths.mean_sharpe * ann:.2f} +/- {cv.paths.sharpe_std * ann:.2f}",
            ),
        ]
        if sr.size:
            lo, mid, hi = np.min(sr), np.median(sr), np.max(sr)
            rows.append(
                (
                    "Path Sharpe ratio, min / median / max (annualised)",
                    f"{lo:.2f} / {mid:.2f} / {hi:.2f}",
                )
            )
        rows.append(("Losing paths", f"{losing} of {cv.paths.n_paths}"))
        return Table(("Quantity", "Value"), rows, frozenset({1}))
    if key == "timing" and report.timing is not None:
        p = report.timing
        rows = [
            (f"{int(d):+d}", f"{sr:.2f}", f"{t:.2f}")
            for d, sr, t in zip(p.delays, p.sharpe_annualized, p.t_stat, strict=True)
        ]
        return Table(("Extra delay (bars)", "Sharpe (ann.)", "t-stat"), rows, frozenset({0, 1, 2}))
    if key == "survivorship" and report.survivorship is not None:
        s = report.survivorship
        rows = [
            ("Assets", str(s.n_assets)),
            ("Years", f"{s.years:.1f}"),
            ("Entered", str(len(s.entered))),
            ("Exited", str(len(s.exited))),
            ("With gaps", str(len(s.with_gaps))),
        ]
        return Table(("Quantity", "Value"), rows, frozenset({1}))
    if key == "costs" and report.costs is not None:
        c = report.costs
        rows = [
            (f"{cost:.1f}", f"{sr:.2f}", f"{mu:.2%}")
            for cost, sr, mu in zip(
                c.costs_bps, c.sharpe_annualized, c.mean_return_annualized, strict=True
            )
        ]
        headers: tuple[str, ...] = ("Cost (bps, one-way)", "Sharpe (ann.)", "Mean return (ann.)")
        return Table(headers, rows, frozenset({0, 1, 2}))
    if key == "capacity" and report.capacity is not None:
        k = report.capacity
        rows = [
            (
                f"{cap:,.0f}",
                f"{sr:.2f}",
                f"{mu:.2%}",
                f"{cost:.2%}",
                "n/a" if math.isnan(part) else f"{part:.2%}",
            )
            for cap, sr, mu, cost, part in zip(
                k.capitals,
                k.sharpe_annualized,
                k.mean_return_annualized,
                k.cost_annualized,
                k.max_participation,
                strict=True,
            )
        ]
        headers = (
            "Capital",
            "Sharpe (ann.)",
            "Mean return (ann.)",
            "Cost (ann.)",
            "Max participation",
        )
        return Table(headers, rows, frozenset(range(5)))
    return None


def _overview(report: AuditReport) -> Table:
    return Table(("Section", "Grade"), [(s.title, s.grade.upper()) for s in report.sections])


def _thresholds(report: AuditReport) -> str:
    th = report.thresholds
    o = th.overfitting
    pbo_fail = f"fail >= {o.pbo_fail}"
    if o.pbo_shared_edge_loss is not None:
        pbo_fail += f" unless the IS winner loses OOS in <= {o.pbo_shared_edge_loss:.0%}"
    cpcv = ""
    if report.cpcv is not None:
        cpcv = (
            f"CPCV ensemble PSR pass >= {th.cpcv_psr_pass}, fail < {th.cpcv_psr_fail}; "
            f"losing CPCV paths pass at none, fail > {th.cpcv_loss_fail:.0%}; "
        )
    return (
        f"DSR pass >= {o.dsr_pass}, fail < {o.dsr_fail}; PBO pass <= {o.pbo_pass}, "
        f"{pbo_fail}; haircut alpha {o.alpha}; HAC / i.i.d. standard error "
        f"warn > {o.se_ratio_warn}; {cpcv}break-even cost >= "
        f"{th.cost_margin}x assumed; participation <= {th.max_participation:.0%}; "
        f"capital <= P&L-maximising at {th.impact_margin:g}x the impact coefficient"
    )


def _assumptions(report: AuditReport) -> list[str]:
    out = [f"{report.periods_per_year:g} periods per year"]
    hac = [a.standard_error == "hac" for a in (report.overfitting, report.cpcv) if a is not None]
    if any(hac):
        out.append("HAC Sharpe-ratio standard errors")
    o, cv = report.overfitting, report.cpcv
    nw = (o is not None and o.hac_bandwidth == "newey_west" and not math.isnan(o.se_ratio)) or (
        cv is not None and cv.standard_error == "hac" and cv.hac_bandwidth == "newey_west"
    )
    if nw:
        out.append("Newey-West bandwidth for the HAC errors")
    if report.cpcv is not None and report.cpcv.correction == "nadeau_bengio":
        out.append("CPCV ensemble error widened for shared training data (Nadeau-Bengio)")
    if report.overfitting is not None and report.overfitting.effective_trials is not None:
        eff = report.overfitting.effective_trials
        if eff.correlation == "long_run":
            aligned = f", lagged trials aligned up to {eff.max_lag} bars" if eff.max_lag else ""
            out.append(f"DSR benchmark from the long-run correlation of the trials{aligned}")
        else:
            out.append("DSR benchmark from the correlation of the trials")
    if report.cost_bps is not None:
        out.append(f"assumed one-way cost {report.cost_bps:g} bps")
    if report.capital is not None:
        out.append(f"deployed capital {report.capital:,.0f}")
    if report.capacity is not None:
        out.append(report.capacity.impact_model)
    return out


# --- Markdown -----------------------------------------------------------------


def _md_cell(s: str) -> str:
    return s.replace("|", "\\|").replace("\n", " ")


def _md_table(table: Table) -> list[str]:
    rule = [" ---: " if i in table.numeric else " --- " for i in range(len(table.headers))]
    lines = ["| " + " | ".join(table.headers) + " |", "|" + "|".join(rule) + "|"]
    lines += ["| " + " | ".join(_md_cell(c) for c in row) + " |" for row in table.rows]
    return lines


def to_markdown(report: AuditReport) -> str:
    """Render the report as GitHub-flavoured Markdown."""
    lines = [
        f"# Backtest audit: {report.grade.upper()}",
        "",
        "Assumptions: " + ", ".join(_assumptions(report)) + ".",
        "",
    ]
    lines += _md_table(_overview(report))
    for s in report.sections:
        lines += ["", f"## {s.title}: {s.grade.upper()}", ""]
        lines += _md_table(_check_table(s))
        detail = _detail_table(report, s.key)
        if detail is not None:
            lines += [""] + _md_table(detail)
    lines += ["", "---", "", _FOOTER.format(th=_thresholds(report)), ""]
    return "\n".join(lines)


# --- Charts (HTML only) -------------------------------------------------------

_CURVE_POINTS = 97
# Widen a chart to show a break-even point up to this factor beyond the table's
# grid; further out the zero crossing would squeeze the part that matters.
_BREAK_EVEN_REACH = 3.0


def _money(v: float) -> str:
    for scale, suffix in ((1e9, "B"), (1e6, "M"), (1e3, "k")):
        if abs(v) >= scale:
            return f"{v / scale:.3g}{suffix}"
    return f"{v:.3g}"


_RANK_BARS_PER_SIDE = 12


def _rank_bins(
    logits: NDArray[np.float64], n_trials: int
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.bool_]]:
    """Distribution of the IS winner's OOS rank, in bars of whole ranks.

    CSCV gives the winner rank ``r`` of ``N`` OOS, ``omega = r / (N + 1)``.
    Ranks ``1 .. L`` with ``L = ceil(N / 2)`` are at or below the median (the
    PBO's ``lambda <= 0``), the rest above. Each side is cut into groups of
    ``g`` ranks starting at the median, so the median is always a bar edge for
    even ``N``; for odd ``N`` the median rank is the last bar of the lower
    side and straddles ``omega = 1/2``. Grouping whole ranks avoids the empty
    and doubled bars that uniform bins over a few discrete values produce.

    Returns the bar edges on the ``omega`` axis, the share of splits per rank
    in each bar (so a bar's area is its share of splits) and which bars are
    at or below the median; the share of splits in those bars is the PBO.
    """
    n = n_trials
    pos = (n + 1) / (1.0 + np.exp(-logits))
    # Ties give half ranks; send each to the side of the median the PBO puts
    # it on: down for even N, where the median itself is a half rank, else up.
    rank = np.ceil(pos - 0.5 - 1e-9) if n % 2 == 0 else np.floor(pos + 0.5 + 1e-9)
    counts = np.bincount(np.clip(rank, 1, n).astype(np.int64) - 1, minlength=n)

    lower = (n + 1) // 2
    g = max(1, math.ceil(lower / _RANK_BARS_PER_SIDE))
    groups = [(max(1, hi - g + 1), hi) for hi in range(lower, 0, -g)][::-1]
    groups += [(lo, min(n, lo + g - 1)) for lo in range(lower + 1, n + 1, g)]

    total = max(int(counts.sum()), 1)
    edges = np.array([(lo - 0.5) / (n + 1) for lo, _ in groups] + [(n + 0.5) / (n + 1)])
    heights = np.array([counts[lo - 1 : hi].sum() / total / (hi - lo + 1) for lo, hi in groups])
    below = np.array([hi <= lower for _, hi in groups])
    return edges, heights, below


def _overfitting_chart(report: AuditReport) -> str | None:
    a = report.overfitting
    if a is None or a.pbo is None or a.pbo.logits.size == 0:
        return None
    p = a.pbo
    edges, heights, below = _rank_bins(p.logits, p.n_trials)
    return bar_chart(
        edges.tolist(),
        heights.tolist(),
        highlight=below.tolist(),
        title="OOS rank of the in-sample winner over the CSCV splits",
        x_label="Relative OOS rank of the IS winner (0.5 = OOS median)",
        y_label="Share of splits per rank",
        vlines=[VLine(0.5, f"PBO {p.pbo:.1%} at or below the median")],
        y_format=lambda v: f"{100 * v:g}%",
    )


_MAX_PATH_BARS = 40


def _path_bins(
    sharpe: NDArray[np.float64], *, include: Sequence[float] = ()
) -> tuple[list[float], list[float]]:
    """Histogram of path Sharpe ratios on round bin edges.

    The bar width is a 1-2-5 step chosen from the spread of the Sharpe ratios
    alone, and the bars then extend to cover the values in ``include`` (zero,
    the ensemble), unless that would take more than ``_MAX_PATH_BARS`` bars,
    when the step is chosen from the whole range. Edges are multiples of the
    step, so zero is an edge whenever the range spans it and every bar lies on
    one side of it. Bar ``i`` holds ``[e_i, e_{i+1})``, the top value included
    in the last bar; heights are shares of the paths.
    """
    lo, hi = float(np.min(sharpe)), float(np.max(sharpe))
    if hi - lo < 1e-9:
        lo, hi = lo - 0.5, hi + 0.5
    lo_all, hi_all = min([lo, *include]), max([hi, *include])
    target = min(max(math.ceil(math.sqrt(sharpe.size)) + 2, 4), 13)
    ticks = linear_ticks(lo, hi, target)
    step = ticks[1] - ticks[0]
    first = math.floor(lo_all / step + 1e-9)
    last = math.ceil(hi_all / step - 1e-9)
    if last - first > _MAX_PATH_BARS:
        edges = linear_ticks(lo_all, hi_all, 13)
    else:
        edges = [round(k * step, 12) for k in range(first, last + 1)]
    idx = np.clip(np.searchsorted(edges, sharpe, side="right") - 1, 0, len(edges) - 2)
    counts = np.bincount(idx, minlength=len(edges) - 1)
    return edges, (counts / sharpe.size).tolist()


def _cpcv_chart(report: AuditReport) -> str | None:
    c = report.cpcv
    if c is None:
        return None
    ann = math.sqrt(report.periods_per_year)
    sr = c.paths.sharpe[np.isfinite(c.paths.sharpe)] * ann
    if sr.size == 0:
        return None
    # Zero and the ensemble stay on the axis so both reference lines are drawn.
    ensemble = c.sharpe * ann
    edges, heights = _path_bins(sr, include=(0.0, ensemble))
    losing = int(np.sum(sr < 0.0))
    return bar_chart(
        edges,
        heights,
        highlight=[b <= 0.0 for b in edges[1:]],
        title="Annualised Sharpe ratio of each CPCV path",
        x_label="Sharpe ratio (ann.)",
        y_label="Share of paths",
        vlines=[
            VLine(0.0, f"{losing} of {c.paths.n_paths} paths lose"),
            VLine(ensemble, f"ensemble {ensemble:.2f}"),
        ],
        y_format=lambda v: f"{100 * v:g}%",
    )


def _timing_chart(report: AuditReport) -> str | None:
    p = report.timing
    if p is None or not np.isfinite(p.sharpe_annualized).any():
        return None
    return line_chart(
        [Series(p.delays.tolist(), p.sharpe_annualized.tolist(), points=True)],
        title="Annualised Sharpe ratio against extra execution delay",
        x_label="Extra delay (bars)",
        y_label="Sharpe (ann.)",
        vlines=[VLine(0.0, "as traded")],
        x_format=lambda v: f"{v:+.0f}" if v else "0",
    )


def _cost_chart(report: AuditReport) -> str | None:
    c = report.costs
    if c is None:
        return None
    hi = float(c.costs_bps.max())
    refs = []
    if report.cost_bps is not None:
        refs.append(VLine(report.cost_bps, f"assumed {report.cost_bps:g} bps"))
    be = c.break_even_bps
    if 0 < be <= _BREAK_EVEN_REACH * hi:
        hi = max(hi, 1.1 * be)
        refs.append(VLine(be, f"break-even {be:.1f} bps"))
    xs = np.linspace(0.0, hi, _CURVE_POINTS)
    ys = [c.at(x) for x in xs]
    if not np.isfinite(ys).any():
        return None
    return line_chart(
        [
            Series(xs.tolist(), ys),
            Series(c.costs_bps.tolist(), c.sharpe_annualized.tolist(), points=True, line=False),
        ],
        title="Annualised net Sharpe ratio against one-way trading cost",
        x_label="One-way cost (bps)",
        y_label="Sharpe (ann.)",
        vlines=refs,
    )


def _capacity_chart(report: AuditReport) -> str | None:
    k = report.capacity
    if k is None:
        return None
    lo, hi = float(k.capitals.min()), float(k.capitals.max())
    refs = []
    if report.capital is not None:
        refs.append(VLine(report.capital, f"deployed {_money(report.capital)}"))
    be = k.break_even_capital
    if lo < be <= _BREAK_EVEN_REACH * hi:
        hi = max(hi, 1.25 * be)
        refs.append(VLine(be, f"break-even {_money(be)}"))
    xs = np.geomspace(lo, hi, _CURVE_POINTS)
    ys = [k.at(x) for x in xs]
    if not np.isfinite(ys).any():
        return None
    title = "Annualised net Sharpe ratio against capital deployed"
    bands = []
    margin = report.thresholds.impact_margin
    if k.impact_coef > 0 and margin > 1:
        y_lo, y_hi = k.impact_coef / margin, k.impact_coef * margin
        low, high = k.with_impact_coef(y_lo), k.with_impact_coef(y_hi)
        bands.append(Band(xs.tolist(), [high.at(x) for x in xs], [low.at(x) for x in xs]))
        title += f"; shaded for impact coefficients {y_lo:.3g} to {y_hi:.3g}"
    return line_chart(
        [
            Series(xs.tolist(), ys),
            Series(k.capitals.tolist(), k.sharpe_annualized.tolist(), points=True, line=False),
        ],
        title=title,
        x_label="Capital (log scale)",
        y_label="Sharpe (ann.)",
        log_x=True,
        vlines=refs,
        x_format=_money,
        bands=bands,
    )


_CHARTS = {
    "overfitting": _overfitting_chart,
    "cpcv": _cpcv_chart,
    "timing": _timing_chart,
    "costs": _cost_chart,
    "capacity": _capacity_chart,
}


# --- HTML ---------------------------------------------------------------------

_CSS = """
:root { --fg: #1b1f24; --bg: #ffffff; --muted: #59636e; --line: #d1d9e0;
  --pass: #1a7f37; --warn: #9a6700; --fail: #cf222e; --accent: #0969da; }
@media (prefers-color-scheme: dark) {
  :root { --fg: #e6edf3; --bg: #0d1117; --muted: #9198a1; --line: #3d444d;
    --pass: #3fb950; --warn: #d29922; --fail: #f85149; --accent: #4493f8; }
}
body { font: 15px/1.5 system-ui, -apple-system, "Segoe UI", sans-serif; color: var(--fg);
  background: var(--bg); max-width: 980px; margin: 0 auto; padding: 24px 16px; }
h1 { font-size: 1.6em; margin: 0 0 4px; }
h2 { font-size: 1.2em; margin: 32px 0 8px; border-bottom: 1px solid var(--line);
  padding-bottom: 4px; }
p.meta, footer { color: var(--muted); font-size: 0.9em; }
.scroll { overflow-x: auto; }
table { border-collapse: collapse; margin: 8px 0 16px; }
th, td { border: 1px solid var(--line); padding: 4px 10px; text-align: left;
  vertical-align: top; }
td.num { text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }
.grade { font-weight: 700; letter-spacing: 0.03em; }
.pass { color: var(--pass); } .warn { color: var(--warn); } .fail { color: var(--fail); }
figure { margin: 8px 0 4px; max-width: 640px; }
svg.chart { display: block; width: 100%; height: auto; }
.chart text { fill: var(--muted); font-size: 12px; }
.chart .grid { stroke: var(--line); stroke-width: 1; }
.chart .zero { stroke: var(--muted); stroke-width: 1; }
.chart .ref { stroke: var(--muted); stroke-width: 1; stroke-dasharray: 4 3; }
.chart .series { fill: none; stroke: var(--accent); stroke-width: 2; }
.chart .band { fill: var(--accent); fill-opacity: 0.15; stroke: none; }
.chart .point, .chart .bar { fill: var(--accent); }
.chart .bar.alt { fill: var(--warn); }
"""

_GRADES = {"PASS", "WARN", "FAIL"}


def _html_cell(text: str, numeric: bool) -> str:
    if text in _GRADES:
        return f'<td class="grade {text.lower()}">{text}</td>'
    cls = ' class="num"' if numeric else ""
    return f"<td{cls}>{html.escape(text)}</td>"


def _html_table(table: Table) -> str:
    head = "".join(f"<th>{html.escape(h)}</th>" for h in table.headers)
    body = "".join(
        "<tr>" + "".join(_html_cell(c, i in table.numeric) for i, c in enumerate(row)) + "</tr>"
        for row in table.rows
    )
    return (
        f'<div class="scroll"><table><thead><tr>{head}</tr></thead>'
        f"<tbody>{body}</tbody></table></div>"
    )


def to_html(report: AuditReport, *, title: str = "Backtest audit") -> str:
    """Render the report as a self-contained HTML page (inline CSS, no scripts)."""
    g = report.grade.upper()
    parts = [
        "<!doctype html>",
        '<html lang="en"><head><meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width, initial-scale=1">',
        f"<title>{html.escape(title)}: {g}</title>",
        f"<style>{_CSS}</style></head><body>",
        f'<h1>{html.escape(title)}: <span class="grade {g.lower()}">{g}</span></h1>',
        f'<p class="meta">Assumptions: {html.escape(", ".join(_assumptions(report)))}.</p>',
        _html_table(_overview(report)),
    ]
    for s in report.sections:
        sg = s.grade.upper()
        parts.append(
            f'<h2>{html.escape(s.title)}: <span class="grade {sg.lower()}">{sg}</span></h2>'
        )
        parts.append(_html_table(_check_table(s)))
        chart = _CHARTS[s.key](report) if s.key in _CHARTS else None
        if chart is not None:
            parts.append(f"<figure>{chart}</figure>")
        detail = _detail_table(report, s.key)
        if detail is not None:
            parts.append(_html_table(detail))
    parts.append(f"<footer>{html.escape(_FOOTER.format(th=_thresholds(report)))}</footer>")
    parts.append("</body></html>")
    return "\n".join(parts) + "\n"
