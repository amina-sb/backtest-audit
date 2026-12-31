"""Audit report card: every check that applies to a backtest, graded in one place.

:func:`audit_backtest` runs the stage A-C checks for which inputs are given
and collects them into an :class:`AuditReport` of sections:

========================  ==========================================  =====================
Section                   Inputs                                      Check(s)
========================  ==========================================  =====================
``overfitting``           ``trials``                                  :func:`audit_overfitting`
``cpcv``                  ``cpcv_paths``                              PSR of the path ensemble,
                                                                      share of losing paths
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
from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike

from backtest_audit.costs import DEFAULT_COSTS_BPS, CostSensitivity, cost_sensitivity
from backtest_audit.cpcv import CPCVPaths
from backtest_audit.hac import sharpe_hac_standard_error
from backtest_audit.haircut import HaircutMethod
from backtest_audit.haircut_bootstrap import BootstrapHaircutMethod
from backtest_audit.leakage import DelayProfile, signal_delay_profile
from backtest_audit.overfitting import (
    _SEVERITY,
    Check,
    Grade,
    HACBandwidth,
    IntervalMethod,
    OverfittingAudit,
    StandardError,
    Thresholds,
    audit_overfitting,
)
from backtest_audit.render import to_html, to_markdown
from backtest_audit.sharpe import probabilistic_sharpe_ratio, sharpe_standard_error
from backtest_audit.slippage import (
    CapacityCurve,
    CapacityUncertainty,
    SlippageModel,
    capacity_curve,
    capacity_uncertainty,
)
from backtest_audit.stats import annualize_sharpe, return_moments
from backtest_audit.survivorship import SurvivorshipReport, survivorship_hints
from backtest_audit.trials import EffectiveTrials, TrialCorrelation

__all__ = ["AuditReport", "CPCVAudit", "ReportThresholds", "Section", "audit_backtest"]

CPCVCorrection = Literal["nadeau_bengio"]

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
    impact_margin:
        The deployed capital passes the impact-coefficient check only if it
        stays at or below the P&L-maximising capital when market impact is
        this many times the model's ``impact_coef``. Published estimates of
        the coefficient vary by about this much (docs/design.md, section 8).
    capacity_confidence:
        With per-asset errors in volatility and volume (``volatility_error``,
        ``volume_error`` of :func:`audit_backtest`), the deployed capital
        passes only if it is at or below the P&L-maximising capital in at
        least this share of the draws.
    cpcv_psr_pass, cpcv_psr_fail:
        PSR vs 0 of the CPCV path ensemble at or above ``cpcv_psr_pass``
        passes; below ``cpcv_psr_fail`` fails.
    cpcv_loss_fail:
        The CPCV section passes the losing-paths check only when no path loses
        money, warns up to this share of losing paths and fails above it.
    """

    overfitting: Thresholds = field(default_factory=Thresholds)
    cost_margin: float = 2.0
    max_participation: float = 0.1
    impact_margin: float = 1.5
    capacity_confidence: float = 0.95
    cpcv_psr_pass: float = 0.95
    cpcv_psr_fail: float = 0.5
    cpcv_loss_fail: float = 0.3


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
class CPCVAudit:
    """CPCV paths with the statistics the report card grades.

    Attributes
    ----------
    paths:
        The out-of-sample paths.
    sharpe:
        Per-period Sharpe ratio of the equal-weight path ensemble,
        :attr:`CPCVPaths.mean_returns`.
    sharpe_se:
        Its standard error, of the kind named by ``standard_error``.
    psr:
        Probability that the ensemble's true Sharpe ratio is above zero.
    standard_error:
        ``"iid"`` (with skew and kurtosis) or ``"hac"``.
    hac_bandwidth:
        Bandwidth rule of the HAC error, ``"andrews"`` or ``"newey_west"``;
        only read when ``standard_error == "hac"``.
    correction:
        ``"nadeau_bengio"`` when the standard error was widened for the
        training data the splits share, else ``None``.
    correction_factor:
        :meth:`CPCVPaths.nadeau_bengio_factor` when ``correction`` is set
        (``nan`` otherwise). ``sharpe_se`` is the larger of the uncorrected
        error and this factor times the i.i.d. error, so it never shrinks.
    """

    paths: CPCVPaths
    sharpe: float
    sharpe_se: float
    psr: float
    standard_error: StandardError
    correction: CPCVCorrection | None = None
    correction_factor: float = math.nan
    hac_bandwidth: HACBandwidth = "andrews"

    @classmethod
    def from_paths(
        cls,
        paths: CPCVPaths,
        *,
        standard_error: StandardError = "iid",
        correction: CPCVCorrection | None = None,
        hac_bandwidth: HACBandwidth = "andrews",
    ) -> CPCVAudit:
        ensemble = paths.mean_returns
        if hac_bandwidth not in ("andrews", "newey_west"):
            raise ValueError(
                f"hac_bandwidth must be 'andrews' or 'newey_west', got {hac_bandwidth!r}"
            )
        mo = return_moments(ensemble)
        iid = sharpe_standard_error(mo.sharpe, mo.n_obs, skew=mo.skew, kurtosis=mo.kurtosis)
        if standard_error == "hac":
            if mo.n_obs < 10:
                raise ValueError("the HAC standard error needs at least 10 rows of CPCV paths")
            se = sharpe_hac_standard_error(ensemble, bandwidth=hac_bandwidth)
        elif standard_error == "iid":
            se = iid
        else:
            raise ValueError(f"standard_error must be 'iid' or 'hac', got {standard_error!r}")
        factor = math.nan
        if correction == "nadeau_bengio":
            factor = paths.nadeau_bengio_factor()
            se = max(se, factor * iid)
        elif correction is not None:
            raise ValueError(f"correction must be None or 'nadeau_bengio', got {correction!r}")
        psr = probabilistic_sharpe_ratio(mo.sharpe, mo.n_obs, standard_error=se)
        return cls(paths, mo.sharpe, se, psr, standard_error, correction, factor, hac_bandwidth)

    def to_dict(self) -> dict[str, Any]:
        return {
            **self.paths.to_dict(),
            "ensemble_sharpe": self.sharpe,
            "ensemble_sharpe_se": self.sharpe_se,
            "psr": self.psr,
            "standard_error": self.standard_error,
            "correction": self.correction,
            "correction_factor": self.correction_factor,
            "hac_bandwidth": self.hac_bandwidth,
        }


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
    cpcv: CPCVAudit | None = None
    timing: DelayProfile | None = None
    survivorship: SurvivorshipReport | None = None
    costs: CostSensitivity | None = None
    capacity: CapacityCurve | None = None
    capacity_uncertainty: CapacityUncertainty | None = None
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
                    f"{ci.label} bootstrap interval {lo:.2f} to {hi:.2f}"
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

        ``overfitting``, ``cpcv``, ``capacity`` and ``capacity_uncertainty``
        hold :meth:`OverfittingAudit.to_dict`, :meth:`CPCVAudit.to_dict`,
        :meth:`CapacityCurve.to_dict` and :meth:`CapacityUncertainty.to_dict`
        when those sections ran. Non-finite
        values (an infinite minimum track record, say) are written as ``None``
        so that the output is strict JSON.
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
            "cpcv": None if self.cpcv is None else _finite(self.cpcv.to_dict()),
            "capacity": None if self.capacity is None else _finite(self.capacity.to_dict()),
            "capacity_uncertainty": None
            if self.capacity_uncertainty is None
            else _finite(self.capacity_uncertainty.to_dict()),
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


def _cpcv_section(audit: CPCVAudit, ppy: float, th: ReportThresholds) -> Section:
    p = audit.paths
    psr_grade: Grade
    if audit.psr >= th.cpcv_psr_pass:
        psr_grade = "pass"
    elif audit.psr < th.cpcv_psr_fail:
        psr_grade = "fail"
    else:
        psr_grade = "warn"
    error = "i.i.d. standard error"
    if audit.standard_error == "hac":
        error = "HAC standard error"
        if audit.hac_bandwidth == "newey_west":
            error += " (Newey-West bandwidth)"
    if audit.correction == "nadeau_bengio":
        error += f", Nadeau-Bengio factor {audit.correction_factor:.2f}"
    psr = Check(
        "cpcv_psr",
        audit.psr,
        psr_grade,
        f"PSR vs 0 {audit.psr:.3f} for the equal-weight ensemble of {p.n_paths} paths "
        f"(annualised Sharpe {annualize_sharpe(audit.sharpe, ppy):.2f}, {error})",
    )
    losing = int(np.sum(p.sharpe < 0.0))
    loss_grade: Grade
    if losing == 0:
        loss_grade = "pass"
    elif p.prob_loss > th.cpcv_loss_fail:
        loss_grade = "fail"
    else:
        loss_grade = "warn"
    lo, hi = (annualize_sharpe(float(f(p.sharpe)), ppy) for f in (np.nanmin, np.nanmax))
    loss = Check(
        "cpcv_losing_paths",
        p.prob_loss,
        loss_grade,
        f"{losing} of {p.n_paths} paths lose money; annualised path Sharpe ratios "
        f"{lo:.2f} to {hi:.2f}",
    )
    return Section("cpcv", "Cross-validated model (CPCV)", (psr, loss))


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


def _capacity_section(
    curve: CapacityCurve,
    capital: float,
    th: ReportThresholds,
    uncertainty: CapacityUncertainty | None = None,
) -> Section:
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
    if curve.impact_coef > 0:
        checks.append(_impact_check(curve, capital, th.impact_margin))
    if uncertainty is not None:
        checks.append(_market_data_check(uncertainty, capital, th.capacity_confidence))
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


def _impact_check(curve: CapacityCurve, capital: float, margin: float) -> Check:
    y = margin * curve.impact_coef
    worse = curve.with_impact_coef(y)
    opt = worse.profit_maximizing_capital
    grade: Grade = "pass" if capital <= opt else "warn"
    return Check(
        "impact_coefficient",
        capital / opt if opt > 0 else math.inf,
        grade,
        f"with Y = {y:.3g} ({margin:g}x the model's) break-even falls to "
        f"{worse.break_even_capital:,.0f} and the P&L-maximising capital to {opt:,.0f}; "
        f"deployed capital is {'below' if grade == 'pass' else 'above'} it",
    )


def _market_data_check(res: CapacityUncertainty, capital: float, confidence: float) -> Check:
    above = float(np.mean(capital > res.profit_maximizing_capital))
    grade: Grade = "pass" if above <= 1.0 - confidence else "warn"
    # the capital that stays at or below the P&L-maximising one in `confidence` of draws
    floor = float(
        np.quantile(res.profit_maximizing_capital, 1.0 - confidence, method="inverted_cdf")
    )
    return Check(
        "market_data_error",
        above,
        grade,
        f"with per-asset errors of {res.volatility_error:.0%} on volatility and "
        f"{res.volume_error:.0%} on volume ({res.effective_assets:.1f} effective assets), "
        f"deployed capital is above the P&L-maximising capital in {above:.0%} of "
        f"{res.break_even_capital.size:,} draws; it is at least {floor:,.0f} in "
        f"{confidence:.0%} of them",
    )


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
    hac_bandwidth: HACBandwidth = "andrews",
    interval: IntervalMethod | None = None,
    seed: int | None = 0,
    trial_correlation: TrialCorrelation = "returns",
    trial_max_lag: int = 0,
    cpcv_paths: CPCVPaths | ArrayLike | None = None,
    cpcv_correction: CPCVCorrection | None = None,
    volatility_error: float = 0.0,
    volume_error: float = 0.0,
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
    hac_bandwidth:
        Bandwidth rule of the HAC errors in the overfitting and CPCV sections,
        ``"andrews"`` or ``"newey_west"`` (see :func:`audit_overfitting`).
    interval, seed:
        Bootstrap confidence interval of the selected Sharpe ratio for the
        overfitting section, ``"percentile"``, ``"studentized"`` or
        ``"calibrated"``, and the seed of its resamples (see
        :func:`audit_overfitting`). Not graded.
    trial_correlation, trial_max_lag:
        Correlation of the configurations for the Gaussian max-T haircuts,
        ``"returns"`` or ``"long_run"``, and the longest delay between
        configurations to align before the long-run one (see
        :func:`audit_overfitting`).
    cpcv_paths:
        Out-of-sample paths of a model validated with
        :class:`~backtest_audit.cpcv.CombinatorialPurgedCV`, or their returns
        as a ``(T, n_paths)`` matrix. Enables the CPCV section, which tests the
        equal-weight ensemble of the paths with the PSR (using
        ``standard_error``) and counts the losing paths. It does not deflate
        for a search over models: pass each candidate's ensemble returns as
        ``trials`` for that.
    cpcv_correction:
        ``"nadeau_bengio"`` widens the ensemble's standard error by
        :meth:`~backtest_audit.cpcv.CPCVPaths.nadeau_bengio_factor` when that
        is above 1, for the positive correlation between splits that share
        training data; it lowered the null pass rate of the PSR from about 6%
        to 3-4% for the models measured in docs/design.md, section 11, and
        from 10% to 8% for one that only learns a direction. Needs
        ``cpcv_paths`` from :meth:`~backtest_audit.cpcv.CombinatorialPurgedCV.paths`,
        not a matrix.
    volatility_error, volume_error:
        Log standard deviations of per-asset errors in the model's
        ``volatility`` and ``dollar_volume``. When either is positive the
        capacity section draws them (:func:`capacity_uncertainty`, 1,000
        draws from ``seed``) and checks the deployed capital against the
        P&L-maximising capital across draws (``capacity_confidence``).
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
    if not (math.isfinite(th.impact_margin) and th.impact_margin >= 1):
        raise ValueError("thresholds.impact_margin must be a number >= 1")
    if not 0 < th.capacity_confidence < 1:
        raise ValueError("thresholds.capacity_confidence must be in (0, 1)")
    for name, err in (("volatility_error", volatility_error), ("volume_error", volume_error)):
        if not (math.isfinite(err) and err >= 0):
            raise ValueError(f"{name} must be a non-negative number")
    market_error = volatility_error > 0 or volume_error > 0
    if market_error and slippage is None:
        raise ValueError("volatility_error and volume_error need slippage and capital")
    if hac_bandwidth not in ("andrews", "newey_west"):
        raise ValueError(f"hac_bandwidth must be 'andrews' or 'newey_west', got {hac_bandwidth!r}")
    if cpcv_correction is not None and cpcv_paths is None:
        raise ValueError("cpcv_correction needs cpcv_paths")
    if trials is None and positions is None and universe is None and cpcv_paths is None:
        raise ValueError("nothing to audit: pass trials, cpcv_paths, positions/returns or universe")

    sections: list[Section] = []
    overfit = timing = surv = costs = cap = unc = None
    cpcv: CPCVAudit | None = None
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
            hac_bandwidth=hac_bandwidth,
            interval=interval,
            seed=seed,
            trial_correlation=trial_correlation,
            trial_max_lag=trial_max_lag,
        )
        sections.append(Section("overfitting", "Overfitting", tuple(overfit.checks())))
    if cpcv_paths is not None:
        paths = (
            cpcv_paths if isinstance(cpcv_paths, CPCVPaths) else CPCVPaths.from_returns(cpcv_paths)
        )
        cpcv = CPCVAudit.from_paths(
            paths,
            standard_error=standard_error,
            correction=cpcv_correction,
            hac_bandwidth=hac_bandwidth,
        )
        sections.append(_cpcv_section(cpcv, periods_per_year, th))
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
        if market_error and slippage.has_impact:
            unc = capacity_uncertainty(
                positions,
                returns,
                slippage,
                volatility_error=volatility_error,
                volume_error=volume_error,
                capital=capital,
                seed=seed,
                periods_per_year=periods_per_year,
            )
        sections.append(_capacity_section(cap, capital, th, unc))

    return AuditReport(
        sections=tuple(sections),
        periods_per_year=float(periods_per_year),
        cost_bps=float(cost_bps) if positions is not None else None,
        capital=None if capital is None else float(capital),
        overfitting=overfit,
        cpcv=cpcv,
        timing=timing,
        survivorship=surv,
        costs=costs,
        capacity=cap,
        capacity_uncertainty=unc,
        thresholds=th,
    )
