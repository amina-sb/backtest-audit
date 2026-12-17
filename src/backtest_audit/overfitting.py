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
when the i.i.d. error is too small (autocorrelated returns).

Grades use simple, documented thresholds (see :class:`Thresholds`); they are
conventions, not statistical guarantees, and can be changed.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike

from backtest_audit.hac import sharpe_hac_standard_error
from backtest_audit.haircut import HaircutMethod, haircut_sharpe_ratios
from backtest_audit.pbo import PBOResult, probability_of_backtest_overfitting
from backtest_audit.sharpe import (
    DeflatedSharpeResult,
    deflated_sharpe_ratio,
    min_track_record_length,
    probabilistic_sharpe_ratio,
    sharpe_standard_error,
)
from backtest_audit.stats import annualize_sharpe, return_moments

__all__ = ["Check", "Grade", "OverfittingAudit", "Thresholds", "audit_overfitting"]

Grade = Literal["pass", "warn", "fail"]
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

    ``sharpe_se_iid`` is the standard error behind ``psr``, ``dsr`` and
    ``min_track_record_length`` (i.i.d. returns, with skew and kurtosis);
    ``sharpe_se_hac`` is :func:`~backtest_audit.hac.sharpe_hac_standard_error`,
    ``nan`` for fewer than 10 observations. ``dsr_hac`` is the DSR recomputed
    with the HAC error.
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
    thresholds: Thresholds = field(default_factory=Thresholds)

    @property
    def haircut(self) -> float:
        """Fractional haircut of the selected Sharpe ratio."""
        return 1.0 - self.haircut_sharpe / self.sharpe if self.sharpe else math.nan

    @property
    def se_ratio(self) -> float:
        """HAC over i.i.d. standard error of the selected Sharpe ratio."""
        return self.sharpe_se_hac / self.sharpe_se_iid

    @property
    def min_track_record_length_hac(self) -> float:
        """MinTRL with the HAC standard error: ``1 + ratio^2 (MinTRL - 1)``.

        MinTRL minus one is proportional to the variance of the Sharpe ratio
        per observation, so it scales with the squared ratio of the errors.
        """
        if math.isinf(self.min_track_record_length):
            return math.inf
        return 1.0 + self.se_ratio**2 * (self.min_track_record_length - 1.0)

    def checks(self) -> list[Check]:
        """Graded individual checks, in a fixed order."""
        th = self.thresholds
        out: list[Check] = []

        d = self.dsr.dsr
        grade: Grade = "pass" if d >= th.dsr_pass else "fail" if d < th.dsr_fail else "warn"
        out.append(
            Check(
                "deflated_sharpe_ratio",
                d,
                grade,
                f"P(true SR > {self.dsr.expected_max_sharpe:.4f}, the expected best of "
                f"{self.n_trials} unskilled trials) = {d:.3f}",
            )
        )

        if self.pbo is not None:
            p = self.pbo.pbo
            grade = "pass" if p <= th.pbo_pass else "fail" if p >= th.pbo_fail else "warn"
            out.append(
                Check(
                    "probability_of_backtest_overfitting",
                    p,
                    grade,
                    f"IS winner ranked in the OOS bottom half in {p:.1%} of "
                    f"{self.pbo.n_combinations} CSCV splits and lost money OOS in "
                    f"{self.pbo.prob_oos_loss:.1%}",
                )
            )

        q = self.haircut_adjusted_p_value
        grade = "pass" if q < th.alpha else "fail"
        out.append(
            Check(
                "multiple_testing_haircut",
                q,
                grade,
                f"{self.haircut_method.upper()}-adjusted p-value {q:.4f}; haircut SR "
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
        if not math.isnan(r):
            grade = "warn" if r > th.se_ratio_warn else "pass"
            detail = f"HAC standard error is {r:.2f}x the i.i.d. one used by PSR, DSR and MinTRL"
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
            "haircut_sharpe": self.haircut_sharpe,
            "haircut": self.haircut,
            "haircut_adjusted_p_value": self.haircut_adjusted_p_value,
            "min_track_record_length": self.min_track_record_length,
            "sharpe_se_iid": self.sharpe_se_iid,
            "sharpe_se_hac": self.sharpe_se_hac,
            "se_ratio": self.se_ratio,
            "dsr_hac": self.dsr_hac,
            "min_track_record_length_hac": self.min_track_record_length_hac,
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
    n_trials: int | None = None,
    periods_per_year: float = 252.0,
    n_splits: int = 16,
    haircut_method: HaircutMethod = "bhy",
    thresholds: Thresholds | None = None,
    n_jobs: int = 1,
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
        Effective number of independent trials for the DSR and the haircut.
        Defaults to ``N``.
    periods_per_year:
        Used only to annualise Sharpe ratios for display.
    n_splits:
        Requested CSCV blocks for the PBO; reduced automatically when ``T``
        is too short. PBO is skipped if fewer than 2 blocks are possible.
    haircut_method:
        p-value adjustment for the haircut (see
        :func:`backtest_audit.haircut.adjust_pvalues`).
    thresholds:
        Grading thresholds; defaults to :class:`Thresholds`.
    n_jobs:
        Threads for the PBO's compiled kernel (see
        :func:`backtest_audit.pbo.probability_of_backtest_overfitting`).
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
    eff_trials = n if n_trials is None else int(n_trials)

    mom = return_moments(m[:, sel])
    dsr = deflated_sharpe_ratio(
        mom.sharpe,
        mom.n_obs,
        n_trials=eff_trials,
        sharpe_variance=float(np.var(sharpes, ddof=1)),
        skew=mom.skew,
        kurtosis=mom.kurtosis,
    )
    psr = probabilistic_sharpe_ratio(mom.sharpe, mom.n_obs, skew=mom.skew, kurtosis=mom.kurtosis)
    mtrl = min_track_record_length(mom.sharpe, skew=mom.skew, kurtosis=mom.kurtosis)
    se_iid = sharpe_standard_error(mom.sharpe, mom.n_obs, skew=mom.skew, kurtosis=mom.kurtosis)
    if t >= 10:
        se_hac = sharpe_hac_standard_error(m[:, sel])
        dsr_hac = probabilistic_sharpe_ratio(
            mom.sharpe, mom.n_obs, benchmark=dsr.expected_max_sharpe, standard_error=se_hac
        )
    else:
        se_hac = dsr_hac = math.nan

    splits = _feasible_splits(t, n_splits)
    pbo = (
        probability_of_backtest_overfitting(m, n_splits=splits, n_jobs=n_jobs)
        if splits >= 2
        else None
    )

    hc = haircut_sharpe_ratios(sharpes, t, method=haircut_method, n_tests=max(eff_trials, n))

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
        thresholds=thresholds or Thresholds(),
    )
