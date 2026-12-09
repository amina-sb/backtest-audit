"""Markdown renderer for :class:`~backtest_audit.report.AuditReport`.

The report shows the overall grade, one table of graded checks per section,
and the supporting table behind each section (Sharpe ratio against delay,
cost or capital).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING, NamedTuple

if TYPE_CHECKING:
    from backtest_audit.report import AuditReport, Section

__all__ = ["to_markdown"]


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
    return (
        f"DSR pass >= {o.dsr_pass}, fail < {o.dsr_fail}; PBO pass <= {o.pbo_pass}, "
        f"fail >= {o.pbo_fail}; haircut alpha {o.alpha}; break-even cost >= "
        f"{th.cost_margin}x assumed; participation <= {th.max_participation:.0%}"
    )


def _assumptions(report: AuditReport) -> list[str]:
    out = [f"{report.periods_per_year:g} periods per year"]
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
