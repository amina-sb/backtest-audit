"""Statistical inference on Sharpe ratios under non-normal returns and selection.

Implements, in per-period (non-annualised) Sharpe units:

* the standard error of the Sharpe ratio estimator under skewed / fat-tailed
  i.i.d. returns (Mertens 2002; Bailey & Lopez de Prado 2012),
* the probabilistic Sharpe ratio, PSR (Bailey & Lopez de Prado 2012),
* the minimum track record length, MinTRL (Bailey & Lopez de Prado 2012),
* the expected maximum Sharpe ratio of ``N`` unskilled trials and the
  deflated Sharpe ratio, DSR (Bailey & Lopez de Prado 2014), also against the
  expected maximum of correlated trials (:mod:`backtest_audit.trials`).

References
----------
Bailey, D. H. and Lopez de Prado, M. (2012). "The Sharpe Ratio Efficient
Frontier." Journal of Risk 15(2).

Bailey, D. H. and Lopez de Prado, M. (2014). "The Deflated Sharpe Ratio:
Correcting for Selection Bias, Backtest Overfitting and Non-Normality."
Journal of Portfolio Management 40(5).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike
from scipy.stats import norm

from backtest_audit.stats import return_moments, sharpe_ratio
from backtest_audit.trials import EffectiveTrials

__all__ = [
    "EULER_MASCHERONI",
    "DeflatedSharpeResult",
    "deflated_sharpe_ratio",
    "deflated_sharpe_ratio_effective",
    "deflated_sharpe_ratio_from_trials",
    "expected_max_sharpe",
    "min_track_record_length",
    "probabilistic_sharpe_ratio",
    "sharpe_standard_error",
]

EULER_MASCHERONI = 0.5772156649015329


def _sharpe_variance_factor(sharpe: float, skew: float, kurtosis: float) -> float:
    """``1 - g3*SR + (g4 - 1)/4 * SR^2``, the non-normal variance inflation term."""
    factor = 1.0 - skew * sharpe + (kurtosis - 1.0) / 4.0 * sharpe**2
    if not factor > 0.0:
        raise ValueError(
            "non-positive Sharpe-ratio variance: the combination of Sharpe ratio, "
            f"skew ({skew:.3g}) and kurtosis ({kurtosis:.3g}) is outside the "
            "region where the asymptotic formula is valid"
        )
    return factor


def _check_n_obs(n_obs: float) -> None:
    if not n_obs > 1:
        raise ValueError(f"n_obs must be greater than 1, got {n_obs}")


def sharpe_standard_error(
    sharpe: float, n_obs: int, *, skew: float = 0.0, kurtosis: float = 3.0
) -> float:
    """Asymptotic standard error of an estimated per-period Sharpe ratio.

    ``sqrt((1 - skew*SR + (kurtosis - 1)/4 * SR^2) / (T - 1))``

    With ``skew=0`` and ``kurtosis=3`` this reduces to Lo's (2002) i.i.d.
    normal result ``sqrt((1 + SR^2 / 2) / (T - 1))``.

    Parameters
    ----------
    sharpe:
        Estimated per-period Sharpe ratio.
    n_obs:
        Number of return observations ``T`` used to estimate it.
    skew, kurtosis:
        Skewness and *non-excess* kurtosis of the returns.
    """
    _check_n_obs(n_obs)
    return math.sqrt(_sharpe_variance_factor(sharpe, skew, kurtosis) / (n_obs - 1))


def probabilistic_sharpe_ratio(
    sharpe: float,
    n_obs: int,
    *,
    benchmark: float = 0.0,
    skew: float = 0.0,
    kurtosis: float = 3.0,
    standard_error: float | None = None,
) -> float:
    """Probability that the true Sharpe ratio exceeds ``benchmark``.

    ``PSR(SR*) = Phi((SR - SR*) * sqrt(T - 1) / sqrt(1 - g3*SR + (g4 - 1)/4 * SR^2))``

    The denominator is :func:`sharpe_standard_error`, which assumes i.i.d.
    returns. Pass ``standard_error`` to use another estimate instead, such as
    :func:`backtest_audit.hac.sharpe_hac_standard_error` for serially dependent
    returns: ``PSR(SR*) = Phi((SR - SR*) / standard_error)``.

    Parameters
    ----------
    sharpe:
        Observed per-period Sharpe ratio.
    n_obs:
        Number of observations ``T``.
    benchmark:
        Per-period Sharpe ratio to beat, ``SR*`` (0 tests for any skill).
    skew, kurtosis:
        Skewness and non-excess kurtosis of the returns. Ignored when
        ``standard_error`` is given.
    standard_error:
        Standard error of ``sharpe`` to use instead of the i.i.d. formula;
        must be positive and finite.

    Returns
    -------
    float
        A probability in ``[0, 1]``. Values above 0.95 are the conventional
        threshold for rejecting ``SR <= SR*``.
    """
    if standard_error is None:
        se = sharpe_standard_error(sharpe, n_obs, skew=skew, kurtosis=kurtosis)
    elif standard_error > 0.0 and math.isfinite(standard_error):
        se = standard_error
    else:
        raise ValueError(f"standard_error must be positive and finite, got {standard_error}")
    return float(norm.cdf((sharpe - benchmark) / se))


def min_track_record_length(
    sharpe: float,
    *,
    benchmark: float = 0.0,
    skew: float = 0.0,
    kurtosis: float = 3.0,
    confidence: float = 0.95,
) -> float:
    """Minimum number of observations needed for ``PSR(benchmark) >= confidence``.

    ``MinTRL = 1 + (1 - g3*SR + (g4 - 1)/4 * SR^2) * (z_conf / (SR - SR*))^2``

    The result is in the same periods as the returns used to estimate
    ``sharpe`` (e.g. days for a daily Sharpe ratio). Returns ``inf`` when the
    observed Sharpe ratio does not exceed the benchmark: no track record is
    long enough in that case.
    """
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be in (0, 1)")
    if sharpe <= benchmark:
        return math.inf
    factor = _sharpe_variance_factor(sharpe, skew, kurtosis)
    z = float(norm.ppf(confidence))
    return 1.0 + factor * (z / (sharpe - benchmark)) ** 2


def expected_max_sharpe(
    n_trials: int, sharpe_variance: float, *, mean_sharpe: float = 0.0
) -> float:
    """Expected maximum Sharpe ratio among ``n_trials`` unskilled strategies.

    Uses the extreme-value approximation from Bailey & Lopez de Prado (2014):

    ``E[max SR] ~ mean + sqrt(V) * ((1 - g) * Phi^-1(1 - 1/N) + g * Phi^-1(1 - 1/(N e)))``

    where ``g`` is the Euler-Mascheroni constant and ``V`` the variance of the
    Sharpe ratios across trials. This is the ``SR_0`` benchmark that the
    deflated Sharpe ratio tests against.

    Parameters
    ----------
    n_trials:
        Number of (effectively independent) strategy configurations tried.
    sharpe_variance:
        Cross-sectional variance of the trials' estimated Sharpe ratios.
    mean_sharpe:
        Expected Sharpe ratio of an unskilled trial (0 under the usual null).
    """
    if n_trials < 1:
        raise ValueError("n_trials must be at least 1")
    if sharpe_variance < 0:
        raise ValueError("sharpe_variance must be non-negative")
    if n_trials == 1:
        return float(mean_sharpe)
    g = EULER_MASCHERONI
    z = (1.0 - g) * norm.ppf(1.0 - 1.0 / n_trials) + g * norm.ppf(1.0 - 1.0 / (n_trials * math.e))
    return float(mean_sharpe + math.sqrt(sharpe_variance) * z)


@dataclass(frozen=True)
class DeflatedSharpeResult:
    """Outcome of a deflated Sharpe ratio test.

    Attributes
    ----------
    dsr:
        Deflated Sharpe ratio: probability that the selected strategy's true
        Sharpe ratio exceeds what the best of ``n_trials`` unskilled strategies
        would be expected to show.
    sharpe:
        Observed per-period Sharpe ratio of the selected strategy.
    expected_max_sharpe:
        The deflation benchmark ``SR_0`` (per period).
    n_obs, n_trials, sharpe_variance, skew, kurtosis:
        Inputs used in the test. With an
        :class:`~backtest_audit.trials.EffectiveTrials` benchmark, ``n_trials``
        is the effective number of trials and ``sharpe_variance`` the null
        variance ``1 / (T - 1)`` of an unskilled trial's Sharpe ratio.
    """

    dsr: float
    sharpe: float
    expected_max_sharpe: float
    n_obs: int
    n_trials: float
    sharpe_variance: float
    skew: float
    kurtosis: float

    def passed(self, confidence: float = 0.95) -> bool:
        """Whether the strategy survives deflation at the given confidence."""
        return self.dsr >= confidence


def deflated_sharpe_ratio(
    sharpe: float,
    n_obs: int,
    *,
    n_trials: int,
    sharpe_variance: float,
    skew: float = 0.0,
    kurtosis: float = 3.0,
    mean_sharpe: float = 0.0,
    standard_error: float | None = None,
) -> DeflatedSharpeResult:
    """Deflated Sharpe ratio: PSR against the expected maximum of ``n_trials``.

    ``DSR = PSR(SR_0)`` with ``SR_0 = expected_max_sharpe(n_trials, sharpe_variance)``.

    Parameters
    ----------
    sharpe:
        Per-period Sharpe ratio of the strategy that was selected.
    n_obs:
        Number of return observations of the selected strategy.
    n_trials:
        Number of independent configurations tried during research.
    sharpe_variance:
        Variance of the per-period Sharpe ratios across those trials.
    skew, kurtosis:
        Skewness and non-excess kurtosis of the selected strategy's returns.
    mean_sharpe:
        Mean Sharpe ratio of an unskilled trial (0 under the null).
    standard_error:
        Standard error of ``sharpe`` to use instead of the i.i.d. formula, as
        in :func:`probabilistic_sharpe_ratio`. The benchmark ``SR_0`` does not
        depend on it.
    """
    sr0 = expected_max_sharpe(n_trials, sharpe_variance, mean_sharpe=mean_sharpe)
    dsr = probabilistic_sharpe_ratio(
        sharpe,
        n_obs,
        benchmark=sr0,
        skew=skew,
        kurtosis=kurtosis,
        standard_error=standard_error,
    )
    return DeflatedSharpeResult(
        dsr=dsr,
        sharpe=float(sharpe),
        expected_max_sharpe=sr0,
        n_obs=int(n_obs),
        n_trials=int(n_trials),
        sharpe_variance=float(sharpe_variance),
        skew=float(skew),
        kurtosis=float(kurtosis),
    )


def deflated_sharpe_ratio_from_trials(
    trial_returns: ArrayLike,
    *,
    selected: int | None = None,
    n_trials: int | EffectiveTrials | None = None,
) -> DeflatedSharpeResult:
    """Deflated Sharpe ratio computed directly from a matrix of trial returns.

    Parameters
    ----------
    trial_returns:
        2-D array of shape ``(T, N)``: one column of periodic returns per
        strategy configuration tried (a pandas DataFrame works).
    selected:
        Column index of the strategy that was chosen. Defaults to the column
        with the highest Sharpe ratio, i.e. what a researcher who simply
        picks the best backtest would do.
    n_trials:
        Number of trials. Defaults to ``N``, the number of columns, and is
        paired with the cross-sectional variance of their Sharpe ratios.
        Do not pass a smaller count for correlated configurations: that
        variance already shrinks with the correlation, and a reduced count on
        top of it understates the benchmark (docs/design.md, section 2,
        "Correlated trials"). Pass the result of
        :func:`~backtest_audit.trials.effective_number_of_trials` on the same
        returns instead: the benchmark is then the simulated expected maximum
        of the correlated trials under the null, ``SR_0 = E[max] / sqrt(T - 1)``.
    """
    m = np.asarray(trial_returns, dtype=np.float64)
    if m.ndim != 2:
        raise ValueError(f"trial_returns must be 2-D (T, N), got shape {m.shape}")
    n_cols = m.shape[1]
    if n_cols < 2:
        raise ValueError("need at least 2 trials to estimate the Sharpe-ratio variance")
    if not np.all(np.isfinite(m)):
        raise ValueError("trial_returns contains NaN or infinite values")
    if isinstance(n_trials, EffectiveTrials) and n_trials.n_trials != n_cols:
        raise ValueError(
            f"effective trials were estimated from {n_trials.n_trials} trials, "
            f"trial_returns has {n_cols}"
        )
    sharpes = np.array([sharpe_ratio(m[:, j]) for j in range(n_cols)])
    if np.any(np.isnan(sharpes)):
        raise ValueError("at least one trial has zero variance")
    if selected is None:
        selected = int(np.argmax(sharpes))
    if not 0 <= selected < n_cols:
        raise ValueError(f"selected must be in [0, {n_cols}), got {selected}")
    moments = return_moments(m[:, selected])
    if isinstance(n_trials, EffectiveTrials):
        return deflated_sharpe_ratio_effective(
            moments.sharpe,
            moments.n_obs,
            n_trials,
            skew=moments.skew,
            kurtosis=moments.kurtosis,
        )
    return deflated_sharpe_ratio(
        moments.sharpe,
        moments.n_obs,
        n_trials=n_cols if n_trials is None else n_trials,
        sharpe_variance=float(np.var(sharpes, ddof=1)),
        skew=moments.skew,
        kurtosis=moments.kurtosis,
    )


def deflated_sharpe_ratio_effective(
    sharpe: float,
    n_obs: int,
    trials: EffectiveTrials,
    *,
    skew: float = 0.0,
    kurtosis: float = 3.0,
    standard_error: float | None = None,
    null_standard_error: float | None = None,
) -> DeflatedSharpeResult:
    """Deflated Sharpe ratio against the expected maximum of correlated trials.

    ``SR_0 = trials.expected_max * se_0``, where ``se_0`` is the standard error
    of an unskilled trial's Sharpe ratio: ``1 / sqrt(T - 1)`` for i.i.d.
    returns (the variance factor of :func:`sharpe_standard_error` is 1 at a
    Sharpe ratio of 0, whatever the skewness and kurtosis).

    Parameters
    ----------
    sharpe, n_obs, skew, kurtosis, standard_error:
        As in :func:`deflated_sharpe_ratio`.
    trials:
        Result of :func:`~backtest_audit.trials.effective_number_of_trials`.
    null_standard_error:
        ``se_0`` to use instead of ``1 / sqrt(T - 1)``, e.g. scaled by the
        ratio of a HAC to the i.i.d. standard error for autocorrelated returns.
    """
    if null_standard_error is None:
        se0 = sharpe_standard_error(0.0, n_obs)
    elif null_standard_error > 0.0 and math.isfinite(null_standard_error):
        se0 = null_standard_error
    else:
        raise ValueError(
            f"null_standard_error must be positive and finite, got {null_standard_error}"
        )
    sr0 = trials.expected_max * se0
    dsr = probabilistic_sharpe_ratio(
        sharpe,
        n_obs,
        benchmark=sr0,
        skew=skew,
        kurtosis=kurtosis,
        standard_error=standard_error,
    )
    return DeflatedSharpeResult(
        dsr=dsr,
        sharpe=float(sharpe),
        expected_max_sharpe=sr0,
        n_obs=int(n_obs),
        n_trials=trials.n_effective,
        sharpe_variance=se0**2,
        skew=float(skew),
        kurtosis=float(kurtosis),
    )
