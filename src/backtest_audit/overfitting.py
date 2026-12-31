"""One-call overfitting audit combining PSR, DSR, MinTRL, PBO and haircuts.

:func:`audit_overfitting` takes the returns of every strategy configuration
that was tried, identifies the one that would be selected (or the one you
pass), and grades it on four complementary questions:

* **DSR** - is its Sharpe ratio significant once the number of trials and
  non-normal returns are accounted for?
* **PBO** - does picking the best in-sample configuration reliably pick a
  good out-of-sample one?
* **Haircut** - does it stay significant after a multiple-testing adjustment?
* **Track record** - is the backtest at least as long as the minimum track
  record length?

A fifth check, **serial dependence**, compares the i.i.d. standard error of the
Sharpe ratio that PSR, DSR and MinTRL rely on with a HAC estimate, and warns
when the i.i.d. error is too small (autocorrelated returns). With
``standard_error="hac"`` the first four checks use the HAC error instead.

Grades use simple, documented thresholds (see :class:`Thresholds`); they are
conventions, not statistical guarantees, and can be changed.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike

from backtest_audit.bootstrap import SharpeInterval, sharpe_confidence_interval
from backtest_audit.hac import _validated_max_lag, sharpe_hac_standard_error
from backtest_audit.haircut import HaircutMethod, haircut_sharpe_ratios
from backtest_audit.haircut_bootstrap import (
    BootstrapHaircutMethod,
    bootstrap_haircut_sharpe_ratios,
)
from backtest_audit.pbo import PBOResult, probability_of_backtest_overfitting
from backtest_audit.sharpe import (
    DeflatedSharpeResult,
    deflated_sharpe_ratio,
    deflated_sharpe_ratio_effective,
    min_track_record_length,
    probabilistic_sharpe_ratio,
    sharpe_standard_error,
)
from backtest_audit.stats import annualize_sharpe, return_moments
from backtest_audit.trials import EffectiveTrials, TrialCorrelation, null_correlation

__all__ = [
    "Check",
    "Grade",
    "HACBandwidth",
    "IntervalMethod",
    "OverfittingAudit",
    "StandardError",
    "Thresholds",
    "audit_overfitting",
]

Grade = Literal["pass", "warn", "fail"]
StandardError = Literal["iid", "hac"]
HACBandwidth = Literal["andrews", "newey_west"]
IntervalMethod = Literal["percentile", "studentized", "calibrated"]

_METHOD_LABELS = {
    "maxt": "max-T",
    "maxt_stepdown": "step-down max-T",
    "bootstrap_maxt": "bootstrap max-T",
    "bootstrap_maxt_stepdown": "bootstrap step-down max-T",
}
_BOOTSTRAP_METHODS = ("bootstrap_maxt", "bootstrap_maxt_stepdown")
_SEVERITY = {"pass": 0, "warn": 1, "fail": 2}


@dataclass(frozen=True)
class Thresholds:
    """Grading thresholds for :func:`audit_overfitting`.

    Attributes
    ----------
    dsr_pass, dsr_fail:
        DSR at or above ``dsr_pass`` passes; below ``dsr_fail`` fails.
    pbo_pass, pbo_fail:
        PBO at or below ``pbo_pass`` passes; at or above ``pbo_fail`` fails.
    pbo_shared_edge_loss:
        A PBO at or above ``pbo_fail`` is graded ``warn`` instead of ``fail``
        when the in-sample winner lost money in at most this share of the
        out-of-sample halves: the configurations share an edge and picking the
        in-sample best adds nothing, which is not the same as having no edge.
        In simulated zero-mean families of 24 configurations this moved at
        most 3% of paths from fail to warn, all of which failed other checks
        (docs/design.md, section 3). ``None`` grades on PBO alone.
    alpha:
        Significance level for the haircut (adjusted p-value) check.
    se_ratio_warn:
        The serial-dependence check warns when the HAC standard error of the
        Sharpe ratio exceeds the i.i.d. one by more than this factor. At 1.2,
        MinTRL is understated by 44% or more. Under i.i.d. returns (normal,
        fat-tailed or GARCH) the ratio's 99th percentile is at most 1.13 at 252
        observations and 1.08 at 1,000 (docs/design.md, section 5).
    """

    dsr_pass: float = 0.95
    dsr_fail: float = 0.5
    pbo_pass: float = 0.2
    pbo_fail: float = 0.5
    pbo_shared_edge_loss: float | None = 0.05
    alpha: float = 0.05
    se_ratio_warn: float = 1.2


@dataclass(frozen=True)
class Check:
    """A single graded audit check."""

    name: str
    value: float
    grade: Grade
    detail: str


@dataclass(frozen=True)
class OverfittingAudit:
    """Result of :func:`audit_overfitting`.

    Sharpe ratios are per period unless the attribute name says
    ``annualized``.

    ``psr``, ``dsr``, ``min_track_record_length`` and the haircut use the
    standard error named by ``standard_error``: ``sharpe_se_iid`` (i.i.d.
    returns, with skew and kurtosis) or ``sharpe_se_hac``
    (:func:`~backtest_audit.hac.sharpe_hac_standard_error`, ``nan`` for fewer
    than 10 observations). ``dsr_hac`` and ``min_track_record_length_hac`` are
    always computed with the HAC error, so they equal ``dsr.dsr`` and
    ``min_track_record_length`` when ``standard_error == "hac"``.
    ``hac_bandwidth`` names the bandwidth rule of every HAC error in the audit.

    ``sharpe_interval`` is the bootstrap confidence interval of the selected
    Sharpe ratio when one was requested; it is reported, not graded.

    ``effective_trials`` is set when the DSR was deflated against the expected
    maximum of the correlated configurations; ``n_trials`` stays the count used
    by the haircut.

    ``trial_correlation`` and ``trial_max_lag`` name the correlation the
    Gaussian max-T haircuts simulated from; other haircuts ignore them.
    """

    selected: int
    n_obs: int
    n_trials: int
    periods_per_year: float
    sharpe: float
    sharpe_annualized: float
    psr: float
    min_track_record_length: float
    dsr: DeflatedSharpeResult
    pbo: PBOResult | None
    haircut_sharpe: float
    haircut_adjusted_p_value: float
    haircut_method: str
    sharpe_se_iid: float = math.nan
    sharpe_se_hac: float = math.nan
    dsr_hac: float = math.nan
    min_track_record_length_hac: float = math.nan
    standard_error: StandardError = "iid"
    thresholds: Thresholds = field(default_factory=Thresholds)
    sharpe_interval: SharpeInterval | None = None
    effective_trials: EffectiveTrials | None = None
    trial_correlation: TrialCorrelation = "returns"
    trial_max_lag: int = 0
    hac_bandwidth: HACBandwidth = "andrews"

    @property
    def haircut(self) -> float:
        """Fractional haircut of the selected Sharpe ratio."""
        return 1.0 - self.haircut_sharpe / self.sharpe if self.sharpe else math.nan

    @property
    def se_ratio(self) -> float:
        """HAC over i.i.d. standard error of the selected Sharpe ratio."""
        return self.sharpe_se_hac / self.sharpe_se_iid

    def checks(self) -> list[Check]:
        """Graded individual checks, in a fixed order."""
        th = self.thresholds
        out: list[Check] = []

        d = self.dsr.dsr
        grade: Grade = "pass" if d >= th.dsr_pass else "fail" if d < th.dsr_fail else "warn"
        trials = f"{self.n_trials} unskilled trials"
        if self.effective_trials is not None:
            trials = (
                f"{self.effective_trials.n_trials} correlated unskilled trials, "
                f"{self.effective_trials.n_effective:.1f} effective"
            )
        out.append(
            Check(
                "deflated_sharpe_ratio",
                d,
                grade,
                f"P(true SR > {self.dsr.expected_max_sharpe:.4f}, the expected best of "
                f"{trials}) = {d:.3f}",
            )
        )

        if self.pbo is not None:
            p = self.pbo.pbo
            loss = self.pbo.prob_oos_loss
            grade = "pass" if p <= th.pbo_pass else "fail" if p >= th.pbo_fail else "warn"
            detail = (
                f"IS winner ranked in the OOS bottom half in {p:.1%} of "
                f"{self.pbo.n_combinations} CSCV splits and lost money OOS in {loss:.1%}"
            )
            shared_edge = th.pbo_shared_edge_loss
            if grade == "fail" and shared_edge is not None and loss <= shared_edge:
                grade = "warn"
                detail += (
                    "; the configurations share an edge, but picking the IS best adds "
                    "nothing over picking any of them"
                )
            out.append(Check("probability_of_backtest_overfitting", p, grade, detail))

        q = self.haircut_adjusted_p_value
        grade = "pass" if q < th.alpha else "fail"
        label = _METHOD_LABELS.get(self.haircut_method, self.haircut_method.upper())
        gaussian_maxt = self.haircut_method in ("maxt", "maxt_stepdown")
        if gaussian_maxt and self.trial_correlation == "long_run":
            aligned = f", aligned up to {self.trial_max_lag} bars" if self.trial_max_lag else ""
            label += f" (long-run correlation{aligned})"
        out.append(
            Check(
                "multiple_testing_haircut",
                q,
                grade,
                f"{label}-adjusted p-value {q:.4f}; haircut SR "
                f"{annualize_sharpe(self.haircut_sharpe, self.periods_per_year):.2f} "
                f"vs {self.sharpe_annualized:.2f} annualised",
            )
        )

        mtrl = self.min_track_record_length
        if math.isinf(mtrl):
            grade, detail = "fail", "Sharpe ratio is not positive; no track record suffices"
        else:
            grade = "pass" if self.n_obs >= mtrl else "warn"
            detail = f"{self.n_obs} observations vs minimum track record of {math.ceil(mtrl)}"
        out.append(Check("min_track_record_length", mtrl, grade, detail))

        r = self.se_ratio
        hac = "HAC standard error"
        if self.hac_bandwidth == "newey_west":
            hac += " (Newey-West bandwidth)"
        if self.standard_error == "hac":
            detail = (
                f"{hac} is {r:.2f}x the i.i.d. one; PSR, DSR, MinTRL and "
                "the haircut use the HAC error"
            )
            out.append(Check("serial_dependence", r, "pass", detail))
        elif not math.isnan(r):
            grade = "warn" if r > th.se_ratio_warn else "pass"
            detail = f"{hac} is {r:.2f}x the i.i.d. one used by PSR, DSR and MinTRL"
            if grade == "warn":
                detail += f"; with it DSR = {self.dsr_hac:.3f}"
                mtrl_hac = self.min_track_record_length_hac
                if not math.isinf(mtrl_hac):
                    detail += f", MinTRL = {math.ceil(mtrl_hac)}"
            out.append(Check("serial_dependence", r, grade, detail))
        return out

    @property
    def grade(self) -> Grade:
        """Overall grade: the worst of the individual checks."""
        return max((c.grade for c in self.checks()), key=_SEVERITY.__getitem__)

    def summary(self) -> str:
        """Plain-text summary suitable for logs and terminals."""
        lines = [
            f"Overfitting audit: {self.grade.upper()}",
            f"  selected configuration : {self.selected} of {self.n_trials}",
            f"  observations           : {self.n_obs}",
            f"  Sharpe (annualised)    : {self.sharpe_annualized:.2f}",
            f"  PSR vs 0               : {self.psr:.3f}",
        ]
        eff = self.effective_trials
        if eff is not None:
            kind = "long-run correlation" if eff.correlation == "long_run" else "correlation"
            lines.append(
                f"  effective trials       : {eff.n_effective:.1f} "
                f"(mean {kind} {eff.mean_correlation:.2f})"
            )
        ci = self.sharpe_interval
        if ci is not None:
            lo, hi = (annualize_sharpe(v, self.periods_per_year) for v in (ci.lower, ci.upper))
            label = f"{ci.confidence:.0%} interval (ann.)"
            lines.append(f"  {label:<23}: [{lo:.2f}, {hi:.2f}], {ci.label}")
        for c in self.checks():
            lines.append(f"  [{c.grade.upper():4}] {c.name}: {c.detail}")
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        """JSON-friendly dictionary of the headline numbers and checks."""
        return {
            "grade": self.grade,
            "selected": self.selected,
            "n_obs": self.n_obs,
            "n_trials": self.n_trials,
            "periods_per_year": self.periods_per_year,
            "sharpe": self.sharpe,
            "sharpe_annualized": self.sharpe_annualized,
            "psr": self.psr,
            "dsr": self.dsr.dsr,
            "expected_max_sharpe": self.dsr.expected_max_sharpe,
            "pbo": None if self.pbo is None else self.pbo.pbo,
            "pbo_prob_oos_loss": None if self.pbo is None else self.pbo.prob_oos_loss,
            "haircut_sharpe": self.haircut_sharpe,
            "haircut": self.haircut,
            "haircut_adjusted_p_value": self.haircut_adjusted_p_value,
            "haircut_method": self.haircut_method,
            "trial_correlation": self.trial_correlation,
            "trial_max_lag": self.trial_max_lag,
            "min_track_record_length": self.min_track_record_length,
            "sharpe_se_iid": self.sharpe_se_iid,
            "sharpe_se_hac": self.sharpe_se_hac,
            "se_ratio": self.se_ratio,
            "dsr_hac": self.dsr_hac,
            "min_track_record_length_hac": self.min_track_record_length_hac,
            "standard_error": self.standard_error,
            "hac_bandwidth": self.hac_bandwidth,
            "sharpe_interval": None
            if self.sharpe_interval is None
            else asdict(self.sharpe_interval),
            "effective_trials": None
            if self.effective_trials is None
            else self.effective_trials.to_dict(),
            "checks": [asdict(c) for c in self.checks()],
            "thresholds": asdict(self.thresholds),
        }


def _feasible_splits(n_obs: int, requested: int) -> int:
    s = min(requested, n_obs // 2)
    return s - (s % 2)


def audit_overfitting(
    trial_returns: ArrayLike,
    *,
    selected: int | None = None,
    n_trials: int | EffectiveTrials | None = None,
    periods_per_year: float = 252.0,
    n_splits: int = 16,
    haircut_method: HaircutMethod | BootstrapHaircutMethod = "bhy",
    thresholds: Thresholds | None = None,
    n_jobs: int = 1,
    standard_error: StandardError = "iid",
    interval: IntervalMethod | None = None,
    seed: int | None = 0,
    trial_correlation: TrialCorrelation = "returns",
    trial_max_lag: int = 0,
    hac_bandwidth: HACBandwidth = "andrews",
) -> OverfittingAudit:
    """Audit a strategy search for backtest overfitting.

    Parameters
    ----------
    trial_returns:
        ``(T, N)`` periodic returns, one column per configuration tried
        (a pandas DataFrame works). Include *all* configurations, not just
        the good ones - the audit is only as honest as this matrix.
    selected:
        Column of the configuration you intend to trade. Defaults to the
        highest Sharpe ratio.
    n_trials:
        Number of trials for the DSR and the haircut. Defaults to ``N``. A
        larger count accounts for configurations that were tried but are not
        in ``trial_returns``; a smaller one is only used by the DSR and is
        anti-conservative there for correlated configurations (see
        :func:`~backtest_audit.sharpe.deflated_sharpe_ratio_from_trials`).
        Pass :func:`~backtest_audit.trials.effective_number_of_trials` of
        ``trial_returns`` instead to deflate against the expected maximum of
        the correlated configurations; the haircut then counts ``N`` tests.
    periods_per_year:
        Used only to annualise Sharpe ratios for display.
    n_splits:
        Requested CSCV blocks for the PBO; reduced automatically when ``T``
        is too short. PBO is skipped if fewer than 2 blocks are possible.
    haircut_method:
        p-value adjustment for the haircut (see
        :func:`backtest_audit.haircut.adjust_pvalues`). ``"maxt"`` simulates the
        family-wise adjustment from the correlation of the trial returns
        (:func:`backtest_audit.haircut.maxt_adjusted_pvalues`); it cannot count
        trials missing from ``trial_returns``. ``"maxt_stepdown"`` is its
        step-down version: the same for the best configuration, milder when
        ``selected`` is a runner-up. ``"bootstrap_maxt"`` and
        ``"bootstrap_maxt_stepdown"`` take the null distribution from
        block-bootstrap resamples of ``trial_returns`` instead of a normal
        model, for fat tails and serial dependence
        (:func:`backtest_audit.haircut_bootstrap.bootstrap_haircut_sharpe_ratios`,
        2,000 resamples); their statistics always use the HAC standard error,
        whatever ``standard_error`` says.
    thresholds:
        Grading thresholds; defaults to :class:`Thresholds`.
    n_jobs:
        Threads for the PBO's compiled kernel (see
        :func:`backtest_audit.pbo.probability_of_backtest_overfitting`).
    standard_error:
        Standard error of the Sharpe ratio used by PSR, DSR, MinTRL and the
        haircut: ``"iid"`` (the published formulas) or ``"hac"``
        (:func:`~backtest_audit.hac.sharpe_hac_standard_error` of each
        configuration; needs at least 10 observations). Use ``"hac"`` for
        autocorrelated returns, e.g. overlapping holding periods; it is noisier
        on short series (docs/design.md, section 5).
    hac_bandwidth:
        Bandwidth rule of the HAC errors: ``"andrews"`` (AR(1) plug-in) or
        ``"newey_west"`` (nonparametric, sees persistent volatility at large
        per-period Sharpe ratios; see
        :func:`~backtest_audit.hac.newey_west_bandwidth`). Applies to the
        serial-dependence check in both modes. The bootstrap max-T haircuts
        keep the Andrews rule: their resampled statistics are studentized with
        block sums, and the observed ones must match them.
    interval:
        Also compute a 95% block-bootstrap confidence interval of the selected
        Sharpe ratio with :func:`~backtest_audit.bootstrap.sharpe_confidence_interval`:
        ``"percentile"`` (stationary bootstrap), ``"studentized"`` (Ledoit &
        Wolf 2008, better coverage on short or persistent series) or
        ``"calibrated"`` (studentized with the block length chosen by
        :func:`~backtest_audit.bootstrap.calibrated_block_length`, closer still
        to 95% on short series at a few seconds' cost). Needs at least 10
        observations. ``None`` (default) skips it.
    seed:
        Seed for the interval's resamples and the max-T haircuts (simulated or
        bootstrap), so that the
        same inputs give the same report. ``None`` draws fresh entropy.
    trial_correlation:
        Correlation of the configurations for ``"maxt"`` and ``"maxt_stepdown"``:
        ``"returns"`` (per-bar) or ``"long_run"``
        (:func:`~backtest_audit.hac.long_run_correlation`), which also sees
        autocorrelation and lead-lag between configurations. Effective trials
        passed as ``n_trials`` carry their own choice.
    trial_max_lag:
        With ``trial_correlation="long_run"``, align configurations that are
        copies of each other up to this many bars apart before the long-run
        correlation (:func:`~backtest_audit.hac.lead_lag_offsets`), so that one
        signal traded at several delays counts as about one test in the max-T
        haircuts. Must be below ``T / 2``; 0 (default) aligns nothing. Like
        ``trial_correlation``, it does not change effective trials passed as
        ``n_trials``.
    """
    m = np.asarray(trial_returns, dtype=np.float64)
    if m.ndim != 2 or m.shape[1] < 2:
        raise ValueError("trial_returns must be 2-D (T, N) with at least 2 columns")
    if not np.all(np.isfinite(m)):
        raise ValueError("trial_returns contains NaN or infinite values")
    t, n = m.shape
    sd = m.std(axis=0, ddof=1)
    if np.any(sd == 0):
        raise ValueError("at least one configuration has zero variance")
    sharpes = m.mean(axis=0) / sd
    sel = int(np.argmax(sharpes)) if selected is None else int(selected)
    if not 0 <= sel < n:
        raise ValueError(f"selected must be in [0, {n}), got {sel}")
    effective: EffectiveTrials | None = None
    if isinstance(n_trials, EffectiveTrials):
        if n_trials.n_trials != n:
            raise ValueError(
                f"effective trials were estimated from {n_trials.n_trials} trials, "
                f"trial_returns has {n}"
            )
        effective, eff_trials = n_trials, n
    else:
        eff_trials = n if n_trials is None else int(n_trials)
    if standard_error not in ("iid", "hac"):
        raise ValueError(f"standard_error must be 'iid' or 'hac', got {standard_error!r}")
    if standard_error == "hac" and t < 10:
        raise ValueError(f"standard_error='hac' needs at least 10 observations, got {t}")
    if hac_bandwidth not in ("andrews", "newey_west"):
        raise ValueError(f"hac_bandwidth must be 'andrews' or 'newey_west', got {hac_bandwidth!r}")
    if trial_correlation not in ("returns", "long_run"):
        raise ValueError(
            f"trial_correlation must be 'returns' or 'long_run', got {trial_correlation!r}"
        )
    trial_max_lag = _validated_max_lag(trial_max_lag, t, "trial_max_lag")
    if trial_max_lag and trial_correlation != "long_run":
        raise ValueError("trial_max_lag needs trial_correlation='long_run'")
    if interval not in (None, "percentile", "studentized", "calibrated"):
        raise ValueError(
            f"interval must be None, 'percentile', 'studentized' or 'calibrated', got {interval!r}"
        )
    if interval is not None and t < 10:
        raise ValueError(f"interval needs at least 10 observations, got {t}")

    mom = return_moments(m[:, sel])
    se_iid = sharpe_standard_error(mom.sharpe, mom.n_obs, skew=mom.skew, kurtosis=mom.kurtosis)
    se_hac = sharpe_hac_standard_error(m[:, sel], bandwidth=hac_bandwidth) if t >= 10 else math.nan
    se = se_hac if standard_error == "hac" else None

    if effective is None:
        dsr = deflated_sharpe_ratio(
            mom.sharpe,
            mom.n_obs,
            n_trials=eff_trials,
            sharpe_variance=float(np.var(sharpes, ddof=1)),
            skew=mom.skew,
            kurtosis=mom.kurtosis,
            standard_error=se,
        )
        sr0_hac = dsr.expected_max_sharpe
    else:
        # The null error of an unskilled trial scales with serial dependence
        # like the selected one's, so the benchmark grows by the same ratio.
        se0 = sharpe_standard_error(0.0, t)
        sr0_hac = effective.expected_max * se0 * se_hac / se_iid
        dsr = deflated_sharpe_ratio_effective(
            mom.sharpe,
            mom.n_obs,
            effective,
            skew=mom.skew,
            kurtosis=mom.kurtosis,
            standard_error=se,
            null_standard_error=None if se is None else se0 * se_hac / se_iid,
        )
    psr = probabilistic_sharpe_ratio(
        mom.sharpe, mom.n_obs, skew=mom.skew, kurtosis=mom.kurtosis, standard_error=se
    )
    mtrl_iid = min_track_record_length(mom.sharpe, skew=mom.skew, kurtosis=mom.kurtosis)
    if math.isnan(se_hac):
        dsr_hac = mtrl_hac = math.nan
    else:
        dsr_hac = probabilistic_sharpe_ratio(
            mom.sharpe, mom.n_obs, benchmark=sr0_hac, standard_error=se_hac
        )
        # MinTRL - 1 is proportional to the per-observation variance of the
        # Sharpe ratio, so it scales with the squared ratio of the errors.
        mtrl_hac = 1.0 + (se_hac / se_iid) ** 2 * (mtrl_iid - 1.0)
    mtrl = mtrl_hac if standard_error == "hac" else mtrl_iid

    splits = _feasible_splits(t, n_splits)
    pbo = (
        probability_of_backtest_overfitting(m, n_splits=splits, n_jobs=n_jobs)
        if splits >= 2
        else None
    )

    trial_se = (
        np.array([sharpe_hac_standard_error(m[:, j], bandwidth=hac_bandwidth) for j in range(n)])
        if standard_error == "hac"
        else None
    )
    if haircut_method in ("maxt", "maxt_stepdown", *_BOOTSTRAP_METHODS) and eff_trials > n:
        raise ValueError(
            f"haircut_method={haircut_method!r} needs the returns of every trial; "
            f"n_trials={eff_trials} but trial_returns has {n} columns"
        )
    # Literal comparisons rather than `in`, so that mypy narrows the type.
    if haircut_method == "bootstrap_maxt" or haircut_method == "bootstrap_maxt_stepdown":
        hc = bootstrap_haircut_sharpe_ratios(
            m, step_down=haircut_method == "bootstrap_maxt_stepdown", seed=seed
        )
    elif haircut_method in ("maxt", "maxt_stepdown"):
        hc = haircut_sharpe_ratios(
            sharpes,
            t,
            method=haircut_method,
            standard_errors=trial_se,
            correlation=null_correlation(m, trial_correlation, trial_max_lag),
            seed=seed,
        )
    else:
        hc = haircut_sharpe_ratios(
            sharpes, t, method=haircut_method, n_tests=max(eff_trials, n), standard_errors=trial_se
        )

    ci = (
        None
        if interval is None
        else sharpe_confidence_interval(
            m[:, sel],
            method="percentile" if interval == "percentile" else "studentized",
            block_length="calibrated" if interval == "calibrated" else None,
            seed=seed,
        )
    )

    return OverfittingAudit(
        selected=sel,
        n_obs=t,
        n_trials=eff_trials,
        periods_per_year=periods_per_year,
        sharpe=mom.sharpe,
        sharpe_annualized=annualize_sharpe(mom.sharpe, periods_per_year),
        psr=psr,
        min_track_record_length=mtrl,
        dsr=dsr,
        pbo=pbo,
        haircut_sharpe=float(hc.haircut_sharpe[sel]),
        haircut_adjusted_p_value=float(hc.adjusted_p_value[sel]),
        haircut_method=haircut_method,
        sharpe_se_iid=se_iid,
        sharpe_se_hac=se_hac,
        dsr_hac=dsr_hac,
        min_track_record_length_hac=mtrl_hac,
        standard_error=standard_error,
        thresholds=thresholds or Thresholds(),
        sharpe_interval=ci,
        effective_trials=effective,
        trial_correlation=trial_correlation,
        trial_max_lag=trial_max_lag,
        hac_bandwidth=hac_bandwidth,
    )
