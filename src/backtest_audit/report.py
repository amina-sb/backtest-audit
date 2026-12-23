"""Audit report card: every check that applies to a backtest, graded in one place.

:func:`audit_backtest` runs the stage A-C checks for which inputs are given
and collects them into an :class:`AuditReport` of sections:

========================  ==========================================  =====================
Section                   Inputs                                      Check(s)
========================  ==========================================  =====================
``overfitting``           ``trials``                                  :func:`audit_overfitting`
``timing``                ``positions`` + ``returns``                 :func:`signal_delay_profile`
``survivorship``          ``universe``                                :func:`survivorship_hints`
``costs``                 ``positions`` + ``returns``                 :func:`cost_sensitivity`
``capacity``              ``positions`` + ``returns`` + ``slippage``  :func:`capacity_curve`
                          + ``capital``
========================  ==========================================  =====================

The timing and survivorship checks are heuristics and never grade worse than
``warn``. The overall grade is the worst section grade.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

from numpy.typing import ArrayLike

from backtest_audit.costs import DEFAULT_COSTS_BPS, CostSensitivity, cost_sensitivity
from backtest_audit.haircut import HaircutMethod
from backtest_audit.haircut_bootstrap import BootstrapHaircutMethod
from backtest_audit.leakage import DelayProfile, signal_delay_profile
from backtest_audit.overfitting import (
    _SEVERITY,
    Check,
    Grade,
    IntervalMethod,
    OverfittingAudit,
    StandardError,
    Thresholds,
    audit_overfitting,
)
from backtest_audit.render import to_html, to_markdown
from backtest_audit.slippage import CapacityCurve, SlippageModel, capacity_curve
from backtest_audit.stats import annualize_sharpe
from backtest_audit.survivorship import SurvivorshipReport, survivorship_hints
from backtest_audit.trials import EffectiveTrials, TrialCorrelation

__all__ = ["AuditReport", "ReportThresholds", "Section", "audit_backtest"]

# Capital levels shown in the capacity table, as multiples of the deployed capital.
_CAPITAL_GRID = (0.1, 0.3, 1.0, 3.0, 10.0)


@dataclass(frozen=True)
class ReportThresholds:
    """Grading thresholds for :func:`audit_backtest`.

    Attributes
    ----------
    overfitting:
        Thresholds for the overfitting section.
    cost_margin:
        The break-even cost must be at least this multiple of the assumed
        cost to pass. Below 1 the strategy loses money and fails.
    max_participation:
        Largest single-bar participation rate at the deployed capital before
        the capacity section warns. The square-root impact law is fitted on
        participation up to about 10%.
    """

    overfitting: Thresholds = field(default_factory=Thresholds)
    cost_margin: float = 2.0
    max_participation: float = 0.1


@dataclass(frozen=True)
class Section:
    """One graded section of an :class:`AuditReport`."""

    key: str
    title: str
    checks: tuple[Check, ...]

    @property
    def grade(self) -> Grade:
        """The worst grade among the section's checks."""
        return _worst(c.grade for c in self.checks)


def _worst(grades: Any) -> Grade:
    worst: Grade = "pass"
    for g in grades:
        if _SEVERITY[g] > _SEVERITY[worst]:
            worst = g
    return worst


@dataclass(frozen=True)
class AuditReport:
    """Graded result of :func:`audit_backtest`.

    The underlying results are kept so that renderers and users can show more
    than the grades; each is ``None`` when its inputs were not given.
    """

    sections: tuple[Section, ...]
    periods_per_year: float
    cost_bps: float | None = None
    capital: float | None = None
    overfitting: OverfittingAudit | None = None
    timing: DelayProfile | None = None
    survivorship: SurvivorshipReport | None = None
    costs: CostSensitivity | None = None
    capacity: CapacityCurve | None = None
    thresholds: ReportThresholds = field(default_factory=ReportThresholds)

    @property
    def grade(self) -> Grade:
        """Overall grade: the worst section grade."""
        return _worst(s.grade for s in self.sections)

    def section(self, key: str) -> Section:
        """The section with the given key."""
        for s in self.sections:
            if s.key == key:
                return s
        raise KeyError(f"no section {key!r}; have {[s.key for s in self.sections]}")

    def summary(self) -> str:
        """Plain-text report suitable for logs and terminals."""
        lines = [f"Backtest audit: {self.grade.upper()}"]
        for s in self.sections:
            lines.append(f"  {s.title} [{s.grade.upper()}]")
            a = self.overfitting
            if s.key == "overfitting" and a is not None and a.sharpe_interval is not None:
                ci = a.sharpe_interval
                lo, hi = (annualize_sharpe(v, a.periods_per_year) for v in (ci.lower, ci.upper))
                lines.append(
                    f"    annualised Sharpe {a.sharpe_annualized:.2f}, {ci.confidence:.0%} "
                    f"{ci.method} bootstrap interval {lo:.2f} to {hi:.2f}"
                )
            for c in s.checks:
                lines.append(f"    [{c.grade.upper():4}] {c.name}: {c.detail}")
        return "\n".join(lines)

    def to_markdown(self) -> str:
        """GitHub-flavoured Markdown report (see :func:`backtest_audit.render.to_markdown`)."""
        return to_markdown(self)

    def to_html(self, *, title: str = "Backtest audit") -> str:
        """Self-contained HTML report (see :func:`backtest_audit.render.to_html`)."""
        return to_html(self, title=title)

    def to_dict(self) -> dict[str, Any]:
        """JSON-friendly dictionary of grades and checks.

        ``overfitting`` holds :meth:`OverfittingAudit.to_dict` when that
        section ran. Non-finite values (an infinite minimum track record, say)
        are written as ``None`` so that the output is strict JSON.
        """
        return {
            "grade": self.grade,
            "periods_per_year": self.periods_per_year,
            "cost_bps": self.cost_bps,
            "capital": self.capital,
            "sections": [
                {
                    "key": s.key,
                    "title": s.title,
                    "grade": s.grade,
                    "checks": [
                        {**asdict(c), "value": c.value if math.isfinite(c.value) else None}
                        for c in s.checks
                    ],
                }
                for s in self.sections
            ],
            "overfitting": None
            if self.overfitting is None
            else _finite(self.overfitting.to_dict()),
            "thresholds": asdict(self.thresholds),
        }


def _finite(obj: Any) -> Any:
    """Replace non-finite floats with ``None`` in nested dicts and lists."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _finite(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_finite(v) for v in obj]
    return obj


def _timing_section(profile: DelayProfile) -> Section:
    sr0, sr1 = profile.at(0), profile.at(1)
    if profile.warnings:
        checks = tuple(Check("signal_delay", sr1, "warn", w) for w in profile.warnings)
    else:
        detail = (
            f"annualised Sharpe {sr0:.2f} at the standard timing, {sr1:.2f} with one extra "
            f"bar of delay"
        )
        checks = (Check("signal_delay", sr1, "pass", detail),)
    return Section("timing", "Execution timing", checks)


def _survivorship_section(rep: SurvivorshipReport) -> Section:
    warns = [h for h in rep.hints if h.severity == "warn"]
    if warns:
        checks = tuple(Check(h.code, float(len(rep.exited)), "warn", h.message) for h in warns)
    else:
        detail = (
            f"{rep.n_assets} assets over {rep.years:.1f} years; {len(rep.entered)} entered, "
            f"{len(rep.exited)} exited"
        )
        checks = (Check("survivorship", float(len(rep.exited)), "pass", detail),)
    return Section("survivorship", "Universe survivorship", checks)


def _cost_section(res: CostSensitivity, cost_bps: float, th: ReportThresholds) -> Section:
    be = res.break_even_bps
    grade: Grade
    if be <= cost_bps:
        grade = "fail"
    elif be < th.cost_margin * cost_bps:
        grade = "warn"
    else:
        grade = "pass"
    margin = "unbounded" if math.isinf(be) else f"{be / cost_bps:.1f}x" if cost_bps else "n/a"
    break_even = Check(
        "break_even_cost",
        be,
        grade,
        f"break-even {be:.1f} bps one-way vs {cost_bps:.1f} bps assumed ({margin} margin); "
        f"annual turnover {res.annual_turnover:.1f}x",
    )
    net = res.at(cost_bps)
    net_grade: Grade = "pass" if net > 0 else "fail"
    net_check = Check(
        "net_sharpe",
        net,
        net_grade,
        f"annualised Sharpe {res.gross_sharpe_annualized:.2f} gross, {net:.2f} net of "
        f"{cost_bps:.1f} bps",
    )
    return Section("costs", "Transaction costs", (break_even, net_check))


def _capacity_section(curve: CapacityCurve, capital: float, th: ReportThresholds) -> Section:
    be, opt = curve.break_even_capital, curve.profit_maximizing_capital
    grade: Grade
    if capital >= be:
        grade = "fail"
        why = "at or above break-even: expected net return is not positive"
    elif capital > opt:
        grade = "warn"
        why = "above the P&L-maximising capital: adding capital lowers dollar P&L"
    else:
        grade = "pass"
        why = "below the P&L-maximising capital"
    checks = [
        Check(
            "deployed_capital",
            capital / be if be > 0 else math.inf,
            grade,
            f"{capital:,.0f} deployed vs break-even {be:,.0f} and P&L-maximising "
            f"{opt:,.0f}; {why}; net Sharpe {curve.at(capital):.2f}",
        )
    ]
    part = float(curve.max_participation[_CAPITAL_GRID.index(1.0)])
    if not math.isnan(part):
        pgrade: Grade = "pass" if part <= th.max_participation else "warn"
        checks.append(
            Check(
                "participation",
                part,
                pgrade,
                f"peak single-bar participation {part:.1%} (impact law fitted up to "
                f"about {th.max_participation:.0%})",
            )
        )
    return Section("capacity", "Capacity", tuple(checks))


def audit_backtest(
    *,
    trials: ArrayLike | None = None,
    selected: int | None = None,
    n_trials: int | EffectiveTrials | None = None,
    positions: Any = None,
    returns: Any = None,
    universe: Any = None,
    cost_bps: float = 5.0,
    costs_bps: Sequence[float] = DEFAULT_COSTS_BPS,
    slippage: SlippageModel | None = None,
    capital: float | None = None,
    periods_per_year: float = 252.0,
    haircut_method: HaircutMethod | BootstrapHaircutMethod = "bhy",
    thresholds: ReportThresholds | None = None,
    n_jobs: int = 1,
    standard_error: StandardError = "iid",
    interval: IntervalMethod | None = None,
    seed: int | None = 0,
    trial_correlation: TrialCorrelation = "returns",
    trial_max_lag: int = 0,
) -> AuditReport:
    """Run every applicable check on a backtest and grade the result.

    Each argument group enables one or more sections; pass whatever you have.

    Parameters
    ----------
    trials, selected, n_trials:
        ``(T, N)`` returns of every configuration tried, the one you intend
        to trade and the number of trials, or
        :func:`~backtest_audit.trials.effective_number_of_trials` of ``trials``
        (see :func:`audit_overfitting`). Enables the overfitting section.
    positions, returns:
        Weights of the selected strategy decided at the close of each bar and
        the asset returns they earn, ``(T,)`` or ``(T, N)``. Enables the
        timing and cost sections.
    universe:
        ``(T, N)`` price panel with NaN for "not in the universe". Enables the
        survivorship section.
    cost_bps:
        One-way cost you expect to pay, in basis points of traded notional.
        The cost section grades the break-even cost against it.
    costs_bps:
        Cost grid kept on the :class:`CostSensitivity` result for display.
    slippage, capital:
        Trading-cost model with market data, and the capital you intend to
        deploy. Together with ``positions`` and ``returns`` they enable the
        capacity section.
    periods_per_year:
        Bars per year, for annualisation and the survivorship history length.
    haircut_method:
        p-value adjustment for the overfitting haircut.
    thresholds:
        Grading thresholds; defaults to :class:`ReportThresholds`.
    n_jobs:
        Threads for the PBO's compiled kernel; ``-1`` uses every CPU.
    standard_error:
        Sharpe-ratio standard error for the overfitting section, ``"iid"`` or
        ``"hac"`` (see :func:`audit_overfitting`).
    interval, seed:
        Bootstrap confidence interval of the selected Sharpe ratio for the
        overfitting section, ``"percentile"`` or ``"studentized"``, and the seed
        of its resamples (see :func:`audit_overfitting`). Not graded.
    trial_correlation, trial_max_lag:
        Correlation of the configurations for the Gaussian max-T haircuts,
        ``"returns"`` or ``"long_run"``, and the longest delay between
        configurations to align before the long-run one (see
        :func:`audit_overfitting`).
    """
    th = thresholds or ReportThresholds()
    if (positions is None) != (returns is None):
        raise ValueError("positions and returns must be given together")
    if (slippage is None) != (capital is None):
        raise ValueError("slippage and capital must be given together")
    if slippage is not None and positions is None:
        raise ValueError("the capacity section needs positions and returns")
    if not (math.isfinite(cost_bps) and cost_bps >= 0):
        raise ValueError("cost_bps must be a non-negative number")
    if capital is not None and not (math.isfinite(capital) and capital > 0):
        raise ValueError("capital must be a positive number")
    if trials is None and positions is None and universe is None:
        raise ValueError("nothing to audit: pass trials, positions/returns or universe")

    sections: list[Section] = []
    overfit = timing = surv = costs = cap = None
    if trials is not None:
        overfit = audit_overfitting(
            trials,
            selected=selected,
            n_trials=n_trials,
            periods_per_year=periods_per_year,
            haircut_method=haircut_method,
            thresholds=th.overfitting,
            n_jobs=n_jobs,
            standard_error=standard_error,
            interval=interval,
            seed=seed,
            trial_correlation=trial_correlation,
            trial_max_lag=trial_max_lag,
        )
        sections.append(Section("overfitting", "Overfitting", tuple(overfit.checks())))
    if positions is not None:
        timing = signal_delay_profile(positions, returns, periods_per_year=periods_per_year)
        sections.append(_timing_section(timing))
    if universe is not None:
        surv = survivorship_hints(universe, periods_per_year=periods_per_year)
        sections.append(_survivorship_section(surv))
    if positions is not None:
        grid = sorted(set(costs_bps) | {cost_bps})
        costs = cost_sensitivity(
            positions, returns, costs_bps=grid, periods_per_year=periods_per_year
        )
        sections.append(_cost_section(costs, cost_bps, th))
    if slippage is not None and capital is not None:
        cap = capacity_curve(
            positions,
            returns,
            slippage,
            capitals=[capital * f for f in _CAPITAL_GRID],
            periods_per_year=periods_per_year,
        )
        sections.append(_capacity_section(cap, capital, th))

    return AuditReport(
        sections=tuple(sections),
        periods_per_year=float(periods_per_year),
        cost_bps=float(cost_bps) if positions is not None else None,
        capital=None if capital is None else float(capital),
        overfitting=overfit,
        timing=timing,
        survivorship=surv,
        costs=costs,
        capacity=cap,
        thresholds=th,
    )
