"""Effective number of trials for correlated strategy configurations.

The deflated Sharpe ratio compares the selected Sharpe ratio with the expected
maximum of ``N`` unskilled trials. Variants of one idea (a look-back of 20 vs 21
days) are correlated, so their maximum is smaller than that of ``N`` independent
trials. This module measures it directly: under the null every trial has a true
Sharpe ratio of zero and the estimated Sharpe ratios are jointly normal with the
correlation matrix of the trial returns, so the expected maximum is a Gaussian
expectation that can be simulated. The *effective number of trials* is the
number of independent trials with the same expected maximum.

See docs/design.md, section 2, "Correlated trials", for the derivation and for
why this is preferred over clustering the trials.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import log_ndtr

from backtest_audit.hac import long_run_correlation

__all__ = [
    "TrialCorrelation",
    "EffectiveTrials",
    "effective_number_of_trials",
    "expected_max_normal",
]

# Eigenvalues below this fraction of the largest are treated as zero, so a
# rank-deficient correlation matrix (more trials than observations, or exact
# duplicates) is factorised without a Cholesky failure.
_EIGEN_RTOL = 1e-10
# Upper end of the root search for n: E[max] of 10^15 normals is about 8.01,
# beyond anything a correlation matrix that fits in memory can produce.
_MAX_N = 1e15
_MAX_EXPECTED = 8.0
# Simulated maxima are produced in chunks of about this many matrix entries.
_CHUNK_ENTRIES = 4_000_000

TrialCorrelation = Literal["returns", "long_run"]


def null_correlation(m: NDArray[np.float64], kind: str, max_lag: int = 0) -> NDArray[np.float64]:
    """Null correlation of the trials' Sharpe ratios: per-bar or long-run.

    ``max_lag`` aligns lagged configurations first and needs ``kind="long_run"``.
    """
    if kind == "returns":
        if max_lag != 0:
            raise ValueError("max_lag needs the long-run correlation (correlation='long_run')")
        return np.atleast_2d(np.corrcoef(m, rowvar=False))
    if kind == "long_run":
        return long_run_correlation(m, max_lag=max_lag)
    raise ValueError(f"correlation must be 'returns' or 'long_run', got {kind!r}")


def correlation_factor(corr: NDArray[np.float64]) -> NDArray[np.float64]:
    """``F`` with ``F @ F.T`` equal to ``corr`` up to the dropped eigenvalues.

    ``standard_normal((k, F.shape[1])) @ F.T`` draws ``k`` rows from ``N(0, corr)``.
    Eigenvalues below ``1e-10`` of the largest are dropped, so singular matrices
    (exact copies, more trials than observations) need no special case.
    """
    eigval, eigvec = np.linalg.eigh(corr)
    keep = eigval > _EIGEN_RTOL * eigval[-1]
    factor = np.asarray(eigvec[:, keep] * np.sqrt(eigval[keep]))
    if _reconstructs(factor, corr):
        return factor
    # A large cluster of equal eigenvalues (equicorrelated trials) leaves the
    # eigenvectors free within the cluster, and a LAPACK build that returns
    # them not quite orthogonal makes F F' miss corr. The SVD takes another
    # LAPACK path and gives the same factor for a positive semi-definite input.
    u, s, _ = np.linalg.svd(corr, hermitian=False)
    keep = s > _EIGEN_RTOL * s[0]
    factor = np.asarray(u[:, keep] * np.sqrt(s[keep]))
    if not _reconstructs(factor, corr):
        raise np.linalg.LinAlgError("could not factor the correlation matrix accurately")
    return factor


def _reconstructs(factor: NDArray[np.float64], corr: NDArray[np.float64]) -> bool:
    """``F F'`` within round-off and the dropped eigenvalues of ``corr``."""
    tol = 1e-8 * max(1.0, float(np.max(np.abs(corr)))) * corr.shape[0]
    return bool(np.max(np.abs(factor @ factor.T - corr)) <= tol)


def expected_max_normal(n: float) -> float:
    """Expected maximum of ``n`` independent standard normal variables.

    ``E[max] = integral of x * n * phi(x) * Phi(x)^(n - 1) dx``, evaluated by
    quadrature, which also defines it for real ``n >= 1``. Exact values:
    0 for ``n = 1``, ``1 / sqrt(pi)`` for ``n = 2``, ``3 / (2 sqrt(pi))`` for
    ``n = 3``.
    """
    if not n >= 1.0:
        raise ValueError(f"n must be at least 1, got {n}")
    if n == 1.0:
        return 0.0
    log_n = math.log(n)
    log_c = log_n - 0.5 * math.log(2.0 * math.pi)

    def density(x: float) -> float:
        return x * math.exp(log_c - 0.5 * x * x + (n - 1.0) * float(log_ndtr(x)))

    # The density of the maximum is concentrated around sqrt(2 log n); split the
    # range there so quad sees the peak.
    peak = math.sqrt(2.0 * log_n)
    lo, _ = quad(density, -np.inf, 0.0)
    mid, _ = quad(density, 0.0, peak, limit=200)
    hi, _ = quad(density, peak, np.inf, limit=200)
    return float(lo + mid + hi)


def _effective_n(expected_max: float) -> float:
    if expected_max <= 0.0:
        return 1.0
    if expected_max >= _MAX_EXPECTED:
        raise ValueError(f"expected maximum {expected_max:.3f} is out of range")
    log_n = brentq(
        lambda s: expected_max_normal(math.exp(s)) - expected_max,
        0.0,
        math.log(_MAX_N),
        xtol=1e-10,
    )
    return float(math.exp(log_n))


@dataclass(frozen=True)
class EffectiveTrials:
    """Expected maximum of correlated unskilled trials.

    Attributes
    ----------
    n_trials:
        Number of configurations (columns) that were tried.
    n_effective:
        Number of independent trials whose expected maximum equals
        ``expected_max``; between 1 and about ``n_trials`` (Monte Carlo error
        can put it slightly above).
    expected_max:
        Expected maximum of the trials' Sharpe ratios under the null, in units
        of the standard error of one Sharpe ratio. Multiply by that error to get
        the deflation benchmark ``SR_0``.
    expected_max_se:
        Monte Carlo standard error of ``expected_max``.
    mean_correlation:
        Average off-diagonal entry of the correlation matrix that was used.
    n_draws:
        Number of simulated maxima (antithetic pairs, so always even).
    correlation:
        ``"returns"`` (per-bar correlation) or ``"long_run"``.
    max_lag:
        Longest delay between configurations that was aligned before the
        long-run correlation; 0 when none was.
    """

    n_trials: int
    n_effective: float
    expected_max: float
    expected_max_se: float
    mean_correlation: float
    n_draws: int
    correlation: str = "returns"
    max_lag: int = 0

    def summary(self) -> str:
        kind = "long-run correlation" if self.correlation == "long_run" else "correlation"
        aligned = f", aligned up to {self.max_lag} bars" if self.max_lag > 0 else ""
        return (
            f"{self.n_trials} trials (mean {kind} {self.mean_correlation:.2f}{aligned}) "
            f"behave like {self.n_effective:.1f} independent trials: "
            f"E[max] = {self.expected_max:.3f} +/- {self.expected_max_se:.3f} standard errors"
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def effective_number_of_trials(
    trial_returns: ArrayLike,
    *,
    n_draws: int = 10_000,
    seed: int | None = 0,
    correlation: TrialCorrelation = "returns",
    max_lag: int = 0,
) -> EffectiveTrials:
    """Effective number of independent trials in a matrix of trial returns.

    Under the null that no configuration has skill, the estimated Sharpe ratios
    of the ``N`` configurations are asymptotically ``N(0, C / (T - 1))``, where
    ``C`` is the correlation matrix of their returns. The expected maximum of
    ``N(0, C)`` is simulated from an eigendecomposition of the sample
    correlation matrix, and the effective number of trials is the ``n`` with
    ``expected_max_normal(n)`` equal to it.

    Parameters
    ----------
    trial_returns:
        ``(T, N)`` periodic returns, one column per configuration tried
        (a pandas DataFrame works).
    n_draws:
        Simulated maxima, rounded up to an even number for antithetic
        pairs. The cost is ``O(n_draws * N^2)``: about 1 s for
        ``N = 1000`` at the default.
    seed:
        Seed for the simulation, so that the same inputs give the same result.
        ``None`` draws fresh entropy.
    correlation:
        ``"returns"`` uses the correlation of the per-bar returns. ``"long_run"``
        uses :func:`~backtest_audit.hac.long_run_correlation`, the correlation of
        the Sharpe ratios when returns are autocorrelated or related at a lag
        (overlapping holding periods, lagged copies of a signal). It costs
        sampling noise on short series; see docs/design.md, section 2.
    max_lag:
        With ``correlation="long_run"``, align configurations that are copies of
        each other up to this many bars apart before estimating the correlation
        (:func:`~backtest_audit.hac.lead_lag_offsets`), so that one signal traded
        at several delays counts as about one trial. 0 (default) aligns nothing.
    """
    m = np.asarray(trial_returns, dtype=np.float64)
    if m.ndim != 2 or m.shape[1] < 2:
        raise ValueError("trial_returns must be 2-D (T, N) with at least 2 columns")
    if m.shape[0] < 3:
        raise ValueError(f"need at least 3 observations, got {m.shape[0]}")
    if not np.all(np.isfinite(m)):
        raise ValueError("trial_returns contains NaN or infinite values")
    if np.any(m.std(axis=0) == 0):
        raise ValueError("at least one trial has zero variance")
    if n_draws < 2:
        raise ValueError(f"n_draws must be at least 2, got {n_draws}")

    n = m.shape[1]
    corr = null_correlation(m, correlation, max_lag)
    factor = correlation_factor(corr)

    # Antithetic pairs: z and -z are equally likely, and max(z) + max(-z) is the
    # range of z, so the pair average has a smaller variance than two
    # independent maxima. Exact copies of one trial then give exactly zero.
    rng = np.random.default_rng(seed)
    n_pairs = (n_draws + 1) // 2
    chunk = max(1, _CHUNK_ENTRIES // n)
    pair_means = np.empty(n_pairs)
    for start in range(0, n_pairs, chunk):
        stop = min(start + chunk, n_pairs)
        z = rng.standard_normal((stop - start, factor.shape[1])) @ factor.T
        pair_means[start:stop] = 0.5 * (z.max(axis=1) - z.min(axis=1))

    expected = float(pair_means.mean())
    off_diagonal = (corr.sum() - np.trace(corr)) / (n * (n - 1))
    return EffectiveTrials(
        n_trials=n,
        n_effective=_effective_n(expected),
        expected_max=expected,
        expected_max_se=float(pair_means.std(ddof=1) / math.sqrt(n_pairs)),
        mean_correlation=float(off_diagonal),
        n_draws=2 * n_pairs,
        correlation=correlation,
        max_lag=int(max_lag),
    )
