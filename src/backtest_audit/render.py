"""Markdown and HTML renderers for :class:`~backtest_audit.report.AuditReport`.

Both renderers show the same content: the overall grade, one table of graded
checks per section, and the supporting table behind each section (Sharpe
ratio against delay, cost or capital). The HTML is a single self-contained
file with inline CSS and no scripts, so it can be attached to a pull request
or archived next to the backtest.
"""

from __future__ import annotations

import html
import math
from collections.abc import Sequence
from typing import TYPE_CHECKING, NamedTuple

from backtest_audit.stats import annualize_sharpe

if TYPE_CHECKING:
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
            label = f"Effective number of trials (mean correlation {eff.mean_correlation:.2f})"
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
    return (
        f"DSR pass >= {o.dsr_pass}, fail < {o.dsr_fail}; PBO pass <= {o.pbo_pass}, "
        f"{pbo_fail}; haircut alpha {o.alpha}; HAC / i.i.d. standard error "
        f"warn > {o.se_ratio_warn}; break-even cost >= "
        f"{th.cost_margin}x assumed; participation <= {th.max_participation:.0%}"
    )


def _assumptions(report: AuditReport) -> list[str]:
    out = [f"{report.periods_per_year:g} periods per year"]
    if report.overfitting is not None and report.overfitting.standard_error == "hac":
        out.append("HAC Sharpe-ratio standard errors")
    if report.overfitting is not None and report.overfitting.effective_trials is not None:
        out.append("DSR benchmark from the correlation of the trials")
    if report.cost_bps is not None:
        out.append(f"assumed one-way cost {report.cost_bps:g} bps")
    if report.capital is not None:
        out.append(f"deployed capital {report.capital:,.0f}")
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


# --- HTML ---------------------------------------------------------------------

_CSS = """
:root { --fg: #1b1f24; --bg: #ffffff; --muted: #59636e; --line: #d1d9e0;
  --pass: #1a7f37; --warn: #9a6700; --fail: #cf222e; }
@media (prefers-color-scheme: dark) {
  :root { --fg: #e6edf3; --bg: #0d1117; --muted: #9198a1; --line: #3d444d;
    --pass: #3fb950; --warn: #d29922; --fail: #f85149; }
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
        detail = _detail_table(report, s.key)
        if detail is not None:
            parts.append(_html_table(detail))
    parts.append(f"<footer>{html.escape(_FOOTER.format(th=_thresholds(report)))}</footer>")
    parts.append("</body></html>")
    return "\n".join(parts) + "\n"
