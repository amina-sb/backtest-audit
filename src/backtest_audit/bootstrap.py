"""Stationary bootstrap for return series with serial dependence.

The standard errors in :mod:`backtest_audit.sharpe` assume i.i.d. returns.
Strategies that hold positions for several bars, or trade slow signals, have
autocorrelated returns, and then those standard errors are wrong - usually too
small. The stationary bootstrap (Politis & Romano 1994) resamples blocks of
random, geometrically distributed length, which keeps the short-range
dependence inside each block; the mean block length is chosen from the data
(Politis & White 2004, with the correction of Patton, Politis & White 2009).

References
----------
Politis, D. N. and Romano, J. P. (1994). "The Stationary Bootstrap." Journal of
the American Statistical Association 89(428).

Politis, D. N. and White, H. (2004). "Automatic Block-Length Selection for the
Dependent Bootstrap." Econometric Reviews 23(1).

Patton, A., Politis, D. N. and White, H. (2009). "Correction to 'Automatic
Block-Length Selection for the Dependent Bootstrap'." Econometric Reviews 28(4).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from backtest_audit.sharpe import sharpe_standard_error
from backtest_audit.stats import as_returns, return_moments

__all__ = [
    "SharpeInterval",
    "circular_block_bootstrap_indices",
    "optimal_block_length",
    "sharpe_confidence_interval",
    "stationary_bootstrap_indices",
]

# Politis & White (2004), section 3.2: autocorrelations below
# c * sqrt(log10(n) / n) count as insignificant, and K_N of them in a row end
# the search for the bandwidth.
_C = 2.0
_K_N = 5
# D = factor * g(0)^2 in Politis & White (2004), section 2.
_D_FACTOR = {"stationary": 2.0, "circular": 4.0 / 3.0}


def _autocovariances(x: NDArray[np.float64], max_lag: int) -> NDArray[np.float64]:
    """``R(k) = (1/n) sum_t (x_t - mean)(x_{t+k} - mean)`` for ``k = 0..max_lag``."""
    n = x.size
    d = x - x.mean()
    return np.array([d[: n - k] @ d[k:] / n for k in range(max_lag + 1)])


def _flat_top(t: NDArray[np.float64]) -> NDArray[np.float64]:
    """Trapezoidal flat-top lag window: 1 on ``|t| <= 1/2``, falling to 0 at ``|t| = 1``."""
    a = np.abs(t)
    return np.clip(2.0 * (1.0 - a), 0.0, 1.0)


def optimal_block_length(returns: ArrayLike, *, kind: str = "stationary") -> float:
    """Block length for the stationary or circular block bootstrap (Politis & White 2004).

    Estimates the block length that minimises the asymptotic mean squared
    error of the bootstrap variance of the sample mean,

    ``b = (2 G^2 / D)^(1/3) n^(1/3)``, with ``G = sum_k lambda(k/M) |k| R(k)``
    and ``D = 2 (sum_k lambda(k/M) R(k))^2`` for the stationary bootstrap or
    ``D = (4/3) (sum_k lambda(k/M) R(k))^2`` for the circular block bootstrap,

    where ``R`` is the sample autocovariance, ``lambda`` the flat-top lag window
    and the bandwidth ``M`` is twice the first lag that starts a run of five
    insignificant autocorrelations. The result is clipped to
    ``[1, ceil(min(3 sqrt(n), n / 3))]``.

    Parameters
    ----------
    returns:
        1-D series of at least 10 returns, without NaN.
    kind:
        ``"stationary"`` (mean of the geometric block lengths) or
        ``"circular"`` (the fixed length; round it for
        :func:`circular_block_bootstrap_indices`). The circular length is
        ``(3/2)^(1/3)``, about 1.145, times the stationary one before clipping.

    Returns
    -------
    float
        Block length in bars; 1 means no detectable dependence. The
        stationary bootstrap draws a new block with probability ``1 / b``.
    """
    if kind not in _D_FACTOR:
        raise ValueError(f"kind must be 'stationary' or 'circular', got {kind!r}")
    x = as_returns(returns, min_obs=10)
    n = x.size
    m_max = math.ceil(math.sqrt(n)) + _K_N
    b_max = math.ceil(min(3.0 * math.sqrt(n), n / 3.0))

    r = _autocovariances(x, min(m_max, n - 1))
    if not r[0] > 0.0:
        raise ValueError("returns are constant; the block length is undefined")
    rho = r[1:] / r[0]
    significant = np.abs(rho) >= _C * math.sqrt(math.log10(n) / n)

    # m_hat is the first lag of the first run of K_N insignificant
    # autocorrelations (lags m_hat .. m_hat + K_N - 1), as in the authors'
    # reference code. Without such a run, take the last significant lag.
    m_hat = None
    for m in range(1, significant.size - _K_N + 2):
        if not significant[m - 1 : m - 1 + _K_N].any():
            m_hat = m
            break
    if m_hat is None:
        m_hat = int(np.flatnonzero(significant)[-1]) + 1
    big_m = min(2 * m_hat, r.size - 1)

    k = np.arange(1, big_m + 1, dtype=np.float64)
    w = _flat_top(k / big_m)
    g = 2.0 * np.sum(w * k * r[1 : big_m + 1])
    long_run = r[0] + 2.0 * np.sum(w * r[1 : big_m + 1])
    # long_run estimates the spectral density at zero (times 2 pi). Near zero -
    # anti-persistent, e.g. over-differenced, series - the sample mean's
    # variance comes from cancellations across distant bars, the optimal block
    # length diverges and the upper bound applies.
    if long_run == 0.0:
        return float(b_max)
    d = _D_FACTOR[kind] * long_run**2
    b = (2.0 * g**2 / d) ** (1.0 / 3.0) * n ** (1.0 / 3.0)
    return float(min(max(b, 1.0), b_max))


def stationary_bootstrap_indices(
    n_obs: int,
    block_length: float,
    n_boot: int,
    *,
    seed: int | np.random.Generator | None = None,
) -> NDArray[np.intp]:
    """Row indices of ``n_boot`` stationary-bootstrap resamples of a length-``n_obs`` series.

    Each resample starts at a uniformly drawn bar and continues with the next
    bar (wrapping around the end) until, with probability ``1 / block_length``
    at every step, it jumps to a new uniformly drawn bar. Block lengths are
    therefore geometric with mean ``block_length``, and every resample is a
    stationary series (Politis & Romano 1994).

    Parameters
    ----------
    n_obs:
        Length of the series and of every resample.
    block_length:
        Mean block length, at least 1 (1 is the i.i.d. bootstrap), for example
        from :func:`optimal_block_length`.
    n_boot:
        Number of resamples.
    seed:
        Seed or generator, for reproducible resamples.

    Returns
    -------
    numpy.ndarray
        Integer array of shape ``(n_boot, n_obs)``; ``x[idx]`` is the resampled
        series for any ``x`` of length ``n_obs``.
    """
    if n_obs < 1 or n_boot < 1:
        raise ValueError(f"n_obs and n_boot must be positive, got {n_obs} and {n_boot}")
    if not (block_length >= 1.0 and math.isfinite(block_length)):
        raise ValueError(f"block_length must be finite and >= 1, got {block_length}")
    rng = np.random.default_rng(seed)
    pos = np.arange(n_obs)
    new_block = rng.random((n_boot, n_obs)) < 1.0 / block_length
    new_block[:, 0] = True
    starts = rng.integers(0, n_obs, size=(n_boot, n_obs))
    # Position at which the block covering each bar began, and where it began
    # in the original series.
    block_pos = np.maximum.accumulate(np.where(new_block, pos, 0), axis=1)
    block_start = np.take_along_axis(starts, block_pos, axis=1)
    return (block_start + (pos - block_pos)) % n_obs


def circular_block_bootstrap_indices(
    n_obs: int,
    block_length: int,
    n_boot: int,
    *,
    seed: int | np.random.Generator | None = None,
) -> NDArray[np.intp]:
    """Row indices of ``n_boot`` circular-block-bootstrap resamples (Politis & Romano 1992).

    Each resample is ``ceil(n_obs / block_length)`` blocks of exactly
    ``block_length`` consecutive bars, each starting at a uniformly drawn bar
    and wrapping around the end of the series. Wrapping gives every bar the same
    chance of being drawn, so the bootstrap mean of the sample mean equals the
    observed mean.

    Parameters
    ----------
    n_obs:
        Length of the series.
    block_length:
        Number of bars per block, at least 1, for example
        ``round(optimal_block_length(x, kind="circular"))``.
    n_boot:
        Number of resamples.
    seed:
        Seed or generator, for reproducible resamples.

    Returns
    -------
    numpy.ndarray
        Integer array of shape ``(n_boot, n_blocks * block_length)``. Rows are
        whole blocks, which block-based standard errors need, so they are
        longer than ``n_obs`` unless ``block_length`` divides it; take
        ``idx[:, :n_obs]`` for resamples of the original length.
    """
    if n_obs < 1 or n_boot < 1:
        raise ValueError(f"n_obs and n_boot must be positive, got {n_obs} and {n_boot}")
    if isinstance(block_length, bool) or not isinstance(block_length, (int, np.integer)):
        raise TypeError(f"block_length must be an integer, got {block_length!r}")
    if not 1 <= block_length <= n_obs:
        raise ValueError(f"block_length must be in [1, n_obs], got {block_length}")
    rng = np.random.default_rng(seed)
    n_blocks = -(-n_obs // block_length)
    starts = rng.integers(0, n_obs, size=(n_boot, n_blocks, 1))
    idx = (starts + np.arange(block_length)) % n_obs
    return idx.reshape(n_boot, n_blocks * block_length)


@dataclass(frozen=True)
class SharpeInterval:
    """Bootstrap confidence interval for a per-period Sharpe ratio.

    Attributes
    ----------
    sharpe:
        Sharpe ratio of the observed series.
    lower, upper:
        Percentile interval of the bootstrap Sharpe ratios.
    confidence:
        Two-sided coverage the interval was computed for.
    standard_error:
        Standard deviation of the bootstrap Sharpe ratios.
    iid_standard_error:
        :func:`~backtest_audit.sharpe.sharpe_standard_error` at the sample skew
        and kurtosis: what PSR, MinTRL and DSR assume.
    block_length:
        Mean block length used.
    n_boot:
        Number of resamples.
    """

    sharpe: float
    lower: float
    upper: float
    confidence: float
    standard_error: float
    iid_standard_error: float
    block_length: float
    n_boot: int

    @property
    def standard_error_ratio(self) -> float:
        """Bootstrap over i.i.d. standard error; above 1, serial dependence widens the error."""
        return self.standard_error / self.iid_standard_error


# Resamples are processed in chunks of about this many elements.
_CHUNK = 1 << 20


def sharpe_confidence_interval(
    returns: ArrayLike,
    risk_free: float = 0.0,
    *,
    confidence: float = 0.95,
    n_boot: int = 5000,
    block_length: float | None = None,
    seed: int | np.random.Generator | None = None,
) -> SharpeInterval:
    """Stationary-bootstrap confidence interval for the per-period Sharpe ratio.

    Resamples the excess returns with :func:`stationary_bootstrap_indices`,
    recomputes the Sharpe ratio of every resample and reports the percentile
    interval and the bootstrap standard error, next to the i.i.d. standard error
    the closed-form tools use.

    Parameters
    ----------
    returns:
        1-D periodic returns, at least 10, without NaN.
    risk_free:
        Per-period risk-free rate subtracted from every observation.
    confidence:
        Two-sided coverage, in (0, 1).
    n_boot:
        Number of resamples.
    block_length:
        Mean block length; ``None`` estimates it with :func:`optimal_block_length`.
        1 gives the i.i.d. bootstrap.
    seed:
        Seed or generator, for reproducible intervals.
    """
    excess = as_returns(returns, min_obs=10) - risk_free
    if not 0.0 < confidence < 1.0:
        raise ValueError(f"confidence must be in (0, 1), got {confidence}")
    if n_boot < 2:
        raise ValueError(f"n_boot must be at least 2, got {n_boot}")
    moments = return_moments(excess)
    if block_length is None:
        block_length = optimal_block_length(excess)
    rng = np.random.default_rng(seed)

    n = excess.size
    chunk = max(1, _CHUNK // n)
    boot = np.empty(n_boot)
    for start in range(0, n_boot, chunk):
        stop = min(start + chunk, n_boot)
        sample = excess[stationary_bootstrap_indices(n, block_length, stop - start, seed=rng)]
        sd = sample.std(axis=1, ddof=1)
        if not np.all(sd > 0.0):
            raise ValueError(
                "a resample has zero variance; the series is too short or too flat "
                "for this block length"
            )
        boot[start:stop] = sample.mean(axis=1) / sd

    alpha = 1.0 - confidence
    lower, upper = np.quantile(boot, [alpha / 2.0, 1.0 - alpha / 2.0])
    return SharpeInterval(
        sharpe=moments.sharpe,
        lower=float(lower),
        upper=float(upper),
        confidence=confidence,
        standard_error=float(boot.std(ddof=1)),
        iid_standard_error=sharpe_standard_error(
            moments.sharpe, n, skew=moments.skew, kurtosis=moments.kurtosis
        ),
        block_length=float(block_length),
        n_boot=n_boot,
    )
