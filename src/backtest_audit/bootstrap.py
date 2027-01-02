"""Block bootstrap for return series with serial dependence.

The standard errors in :mod:`backtest_audit.sharpe` assume i.i.d. returns.
Strategies that hold positions for several bars, or trade slow signals, have
autocorrelated returns, and then those standard errors are wrong - usually too
small. The stationary bootstrap (Politis & Romano 1994) resamples blocks of
random, geometrically distributed length, which keeps the short-range
dependence inside each block; the mean block length is chosen from the data
(Politis & White 2004, with the correction of Patton, Politis & White 2009).
The studentized interval of Ledoit & Wolf (2008) uses fixed-length circular
blocks (Politis & Romano 1992) instead.

References
----------
Brockwell, P. J. and Davis, R. A. (1991). Time Series: Theory and Methods,
2nd ed. Springer.

Gotze, F. and Kunsch, H. R. (1996). "Second-Order Correctness of the Blockwise
Bootstrap for Stationary Observations." Annals of Statistics 24(5).

Ledoit, O. and Wolf, M. (2008). "Robust Performance Hypothesis Testing with the
Sharpe Ratio." Journal of Empirical Finance 15(5).

Politis, D. N. and Romano, J. P. (1992). "A Circular Block-Resampling Procedure
for Stationary Data." In Exploring the Limits of Bootstrap, Wiley.

Politis, D. N. and Romano, J. P. (1994). "The Stationary Bootstrap." Journal of
the American Statistical Association 89(428).

Politis, D. N. and White, H. (2004). "Automatic Block-Length Selection for the
Dependent Bootstrap." Econometric Reviews 23(1).

Patton, A., Politis, D. N. and White, H. (2009). "Correction to 'Automatic
Block-Length Selection for the Dependent Bootstrap'." Econometric Reviews 28(4).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import signal

from backtest_audit.hac import _sharpe_influence, sharpe_hac_standard_error
from backtest_audit.sharpe import sharpe_standard_error
from backtest_audit.stats import as_returns, return_moments

__all__ = [
    "BlockLengthCalibration",
    "SharpeInterval",
    "calibrated_block_length",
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
        Confidence bounds.
    confidence:
        Two-sided coverage the interval was computed for.
    standard_error:
        Serial-dependence-robust standard error: the standard deviation of the
        bootstrap Sharpe ratios (percentile method) or the HAC standard error
        the interval is scaled by (studentized method).
    iid_standard_error:
        :func:`~backtest_audit.sharpe.sharpe_standard_error` at the sample skew
        and kurtosis: what PSR, MinTRL and DSR assume.
    block_length:
        Mean block length (stationary bootstrap) or block length (circular
        block bootstrap) used.
    n_boot:
        Number of resamples.
    method:
        ``"percentile"`` or ``"studentized"``.
    block_length_choice:
        How the block length was chosen: ``"plug_in"`` (Politis-White),
        ``"calibrated"`` (:func:`calibrated_block_length`) or ``"given"``.
    """

    sharpe: float
    lower: float
    upper: float
    confidence: float
    standard_error: float
    iid_standard_error: float
    block_length: float
    n_boot: int
    method: str = "percentile"
    block_length_choice: str = "plug_in"

    @property
    def label(self) -> str:
        """Method for reports, naming a calibrated block length."""
        if self.block_length_choice == "calibrated":
            return f"{self.method} (calibrated block length {self.block_length:.0f})"
        return self.method

    @property
    def standard_error_ratio(self) -> float:
        """Robust over i.i.d. standard error; above 1, serial dependence widens the error."""
        return self.standard_error / self.iid_standard_error


# Resamples are processed in chunks of about this many elements.
_CHUNK = 1 << 20

_ZERO_VARIANCE = (
    "a resample has zero variance; the series is too short or too flat for this block length"
)


def _bootstrap_sharpe(sample: NDArray[np.float64]) -> NDArray[np.float64]:
    sd = sample.std(axis=1, ddof=1)
    if not np.all(sd > 0.0):
        raise ValueError(_ZERO_VARIANCE)
    result: NDArray[np.float64] = sample.mean(axis=1) / sd
    return result


def _percentile_interval(
    excess: NDArray[np.float64],
    confidence: float,
    n_boot: int,
    block_length: float,
    rng: np.random.Generator,
) -> tuple[float, float, float]:
    n = excess.size
    chunk = max(1, _CHUNK // n)
    boot = np.empty(n_boot)
    for start in range(0, n_boot, chunk):
        stop = min(start + chunk, n_boot)
        idx = stationary_bootstrap_indices(n, block_length, stop - start, seed=rng)
        boot[start:stop] = _bootstrap_sharpe(excess[idx])
    alpha = 1.0 - confidence
    lower, upper = np.quantile(boot, [alpha / 2.0, 1.0 - alpha / 2.0])
    return float(lower), float(upper), float(boot.std(ddof=1))


def _circular_block_sums(
    x: NDArray[np.float64], block_length: int
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Sums of ``x`` and ``x^2`` over the circular block starting at every bar."""
    wrapped = np.concatenate([x, x[: block_length - 1]])
    sums = []
    for y in (wrapped, wrapped * wrapped):
        c = np.concatenate([[0.0], np.cumsum(y)])
        sums.append(c[block_length:] - c[:-block_length])
    return sums[0], sums[1]


def _studentized_quantile(
    excess: NDArray[np.float64],
    sharpe: float,
    confidence: float,
    n_boot: int,
    block_length: int,
    rng: np.random.Generator,
) -> float:
    """``confidence`` quantile of ``|t*|`` over circular-block resamples.

    A resample is ``n_blocks`` whole circular blocks, so its moments and the
    block sums of its influence series follow from the sums of ``d`` and
    ``d^2`` over each block (``d`` the returns minus their mean): ``O(T / b)``
    work per resample instead of ``O(T)``. The resamples are the ones
    :func:`circular_block_bootstrap_indices` draws from the same generator.
    """
    n = excess.size
    b = block_length
    n_blocks = -(-n // b)
    length = n_blocks * b
    mean = float(excess.mean())
    d = excess - mean
    s1, s2 = _circular_block_sums(d, b)
    # A resample is flat only if all its values are equal, which sums of
    # squares cannot decide exactly; block extremes can.
    windows = np.lib.stride_tricks.sliding_window_view(np.concatenate([d, d[: b - 1]]), b)
    block_min, block_max = windows.min(axis=1), windows.max(axis=1)

    chunk = max(1, _CHUNK // length)
    t = np.empty(n_boot)
    for start in range(0, n_boot, chunk):
        stop = min(start + chunk, n_boot)
        starts = rng.integers(0, n, size=(stop - start, n_blocks))
        if np.any(block_max[starts].max(axis=1) == block_min[starts].min(axis=1)):
            raise ValueError(_ZERO_VARIANCE)
        a1, a2 = s1[starts], s2[starts]
        delta = a1.sum(axis=1) / length
        m1 = mean + delta
        v = a2.sum(axis=1) / length - delta * delta
        boot = m1 / np.sqrt(v * (length / (length - 1)))
        # Influence series z = v^(-3/2) (v u - m1 (u^2 - v) / 2) with
        # u = x - m1 = d - delta, summed over each block. Gotze & Kunsch (1996):
        # the long-run variance of z in the bootstrap world is the mean square
        # of its scaled block sums.
        sum_u = a1 - b * delta[:, None]
        sum_u2 = a2 - 2.0 * delta[:, None] * a1 + b * (delta * delta)[:, None]
        z_sums = v[:, None] * sum_u - 0.5 * m1[:, None] * (sum_u2 - b * v[:, None])
        boot_se = np.sqrt((z_sums**2).mean(axis=1) / b / length) / v**1.5
        # A resample whose blocks all start at the same bar is one block
        # repeated: its influence sums are zero up to round-off and t* is
        # undefined. Counting it as |t*| = inf widens the interval, as dividing
        # by round-off did, without depending on the size of the round-off.
        repeated = np.all(starts == starts[:, :1], axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            t[start:stop] = np.where(repeated, np.inf, np.abs(boot - sharpe) / boot_se)
    q = float(np.quantile(t, confidence))
    # Linear interpolation between two infinite order statistics gives NaN.
    return math.inf if math.isnan(q) else q


# Candidate block lengths for the calibration; those above the Politis-White
# upper bound for the series length are dropped.
_CALIBRATION_GRID = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64)
# Largest root modulus of the pseudo world's AR polynomial; for an AR(1) this
# is the same cap on the coefficient as Andrews' bandwidth in hac.py.
_MAX_ROOT = 0.97


@dataclass(frozen=True)
class BlockLengthCalibration:
    """Block length of the studentized interval chosen by calibration.

    Attributes
    ----------
    block_length:
        Candidate whose coverage in the pseudo world is closest to
        ``confidence``; the shortest one on ties.
    block_lengths, coverage:
        Candidates and the share of pseudo series whose interval covered the
        pseudo world's Sharpe ratio with each.
    confidence:
        Coverage the interval is calibrated for.
    plug_in_block_length:
        Politis-White length the interval uses without calibration, rounded.
    ar_coefficients:
        Coefficients ``a_1 .. a_p`` of the pseudo world's autoregression,
        ``x_t - m = a_1 (x_{t-1} - m) + ... + a_p (x_{t-p} - m) + e_t``,
        after the cap on its roots; empty for order 0.
    true_sharpe:
        Sharpe ratio of the pseudo world's stationary distribution.
    n_pseudo, n_boot:
        Pseudo series, and resamples per pseudo series and candidate.
    bias_corrected:
        Whether the AR(1) coefficient was corrected for its small-sample bias.
    """

    block_length: int
    block_lengths: tuple[int, ...]
    coverage: tuple[float, ...]
    confidence: float
    plug_in_block_length: int
    ar_coefficients: tuple[float, ...]
    true_sharpe: float
    n_pseudo: int
    n_boot: int
    bias_corrected: bool = False

    @property
    def ar_order(self) -> int:
        """Order ``p`` of the pseudo world's autoregression."""
        return len(self.ar_coefficients)


def _max_ar_order(n_obs: int) -> int:
    """Largest order searched: ``10 log10(T)`` as in R's ``ar()``, at most ``T / 5``."""
    return min(math.floor(10.0 * math.log10(n_obs)), n_obs // 5)


def _levinson_durbin(
    acov: NDArray[np.float64],
) -> tuple[list[NDArray[np.float64]], NDArray[np.float64]]:
    """Yule-Walker AR fits of every order up to ``len(acov) - 1``.

    Returns the coefficients of each order and its innovation variance. The
    biased autocovariances of a non-constant series are positive definite, so
    the variances stay positive in exact arithmetic; the recursion stops if
    round-off takes one to zero.
    """
    a = np.empty(0)
    v = float(acov[0])
    fits, variances = [a], [v]
    for m in range(1, acov.size):
        k = (acov[m] - a @ acov[m - 1 : 0 : -1]) / v
        a = np.concatenate([a - k * a[::-1], [k]])
        v *= 1.0 - k * k
        if not v > 0.0:
            break
        fits.append(a)
        variances.append(v)
    return fits, np.array(variances)


def _root_modulus(coefficients: NDArray[np.float64]) -> float:
    """Largest modulus of the roots of ``z^p - a_1 z^(p-1) - ... - a_p``."""
    if coefficients.size == 0:
        return 0.0
    return float(np.abs(np.roots(np.concatenate([[1.0], -coefficients]))).max())


def _ar_variance_ratio(coefficients: NDArray[np.float64]) -> float:
    """Stationary variance of an AR(p) per unit innovation variance.

    Steps the Levinson recursion down to the reflection coefficients
    ``k_1 .. k_p``; the ratio is ``1 / prod(1 - k_m^2)`` (Brockwell & Davis
    1991, section 5.2). Requires a stationary model, where every ``|k_m| < 1``.
    """
    a = coefficients
    ratio = 1.0
    for m in range(a.size, 0, -1):
        k = a[m - 1]
        ratio /= 1.0 - k * k
        head = a[: m - 1]
        a = (head + k * head[::-1]) / (1.0 - k * k)
    return ratio


def _ar_pseudo_world(
    excess: NDArray[np.float64], order: int | str = "aic", *, bias_correct: bool = False
) -> tuple[NDArray[np.float64], NDArray[np.float64], float]:
    """AR(p) fit around the sample mean: coefficients, centred residuals, model Sharpe ratio.

    Yule-Walker estimates, with ``p`` chosen by AIC, ``T log(s_p^2) + 2p``
    over ``0 .. _max_ar_order(T)``, or fixed. ``bias_correct`` (order 1 only)
    replaces the lag-one autocorrelation ``r`` by ``(T r + 1) / (T - 4)``, the
    coefficient whose expected estimate is ``r`` to ``O(1 / T)``: the
    Yule-Walker bias with an estimated mean is ``-(1 + 4 phi) / T``
    (Tjostheim & Paulsen 1983). If the largest root modulus
    ``r`` exceeds ``_MAX_ROOT``, ``a_k`` is multiplied by
    ``(_MAX_ROOT / r)^k``, which scales every root by the same factor.
    """
    n = excess.size
    mean = float(excess.mean())
    d = excess - mean
    max_order = _max_ar_order(n) if order == "aic" else int(order)
    acov = _autocovariances(excess, max_order)
    if not acov[0] > 0.0:
        raise ValueError("returns are constant; the Sharpe ratio is undefined")
    fits, variances = _levinson_durbin(acov)
    if order == "aic":
        aic = n * np.log(variances) + 2.0 * np.arange(variances.size)
        p = int(np.argmin(aic))
    else:
        p = int(order)
        if p >= len(fits):
            raise ValueError(
                f"an AR({len(fits) - 1}) already predicts the returns exactly; "
                f"ar_order={p} is degenerate"
            )
    a = fits[p]
    if bias_correct:
        if p != 1:
            raise ValueError(f"the bias correction is for an AR(1), not an AR({p})")
        a = (n * a + 1.0) / (n - 4.0)
    r = _root_modulus(a)
    if r > _MAX_ROOT:
        a = a * (_MAX_ROOT / r) ** np.arange(1, p + 1)
    resid = signal.lfilter(np.concatenate([[1.0], -a]), [1.0], d)[p:]
    resid -= resid.mean()
    resid_var = float(resid @ resid) / resid.size
    if not resid_var > 0.0:
        raise ValueError("the AR residuals are constant; the pseudo world is degenerate")
    # Residuals are drawn i.i.d. from their empirical distribution, so the
    # stationary variance of the pseudo world is resid_var times the ratio.
    true_sharpe = mean / math.sqrt(resid_var * _ar_variance_ratio(a))
    return a, resid, true_sharpe


def _simulate_ar(
    coefficients: NDArray[np.float64],
    resid: NDArray[np.float64],
    mean: float,
    n_obs: int,
    n_series: int,
    rng: np.random.Generator,
) -> NDArray[np.float64]:
    # Long enough a burn-in that the start values have decayed to about 1e-6
    # of their size: the slowest mode falls like r^t.
    r = _root_modulus(coefficients)
    burn = coefficients.size
    if r > 0.0:
        burn = max(burn, math.ceil(math.log(1e-6) / math.log(r)))
    e = rng.choice(resid, size=(n_series, burn + n_obs))
    x = signal.lfilter([1.0], np.concatenate([[1.0], -coefficients]), e, axis=1)
    result: NDArray[np.float64] = mean + x[:, burn:]
    return result


def calibrated_block_length(
    returns: ArrayLike,
    risk_free: float = 0.0,
    *,
    confidence: float = 0.95,
    block_lengths: Sequence[int] | None = None,
    ar_order: int | str = 1,
    bias_correct: bool = False,
    n_pseudo: int = 200,
    n_boot: int = 299,
    seed: int | np.random.Generator | None = None,
) -> BlockLengthCalibration:
    """Block length for the studentized interval, calibrated for coverage.

    Algorithm 3.1 of Ledoit & Wolf (2008): fit a model to the returns,
    simulate ``n_pseudo`` series of the same length from it, build the
    studentized interval of :func:`sharpe_confidence_interval` on each with
    every candidate block length, and keep the candidate whose share of
    intervals that cover the model's Sharpe ratio is closest to
    ``confidence``. The model is an autoregression around the sample mean,
    an AR(1) by default, with residuals resampled i.i.d., so it reproduces
    the returns' short-range autocorrelation and marginal shape but not
    volatility clustering (docs/design.md, section 2).

    Every candidate is evaluated on the same pseudo series and with the same
    random numbers per series, so the differences between their coverages
    are not blurred by drawing new data for each.

    Parameters
    ----------
    returns:
        1-D periodic returns, at least 10, without NaN.
    risk_free:
        Per-period risk-free rate subtracted from every observation.
    confidence:
        Two-sided coverage, in (0, 1).
    block_lengths:
        Candidate block lengths, each shorter than the series. ``None`` uses
        1, 2, 3, 4, 6, 8, 12, 16, 24, ... up to the Politis-White upper bound
        ``ceil(min(3 sqrt(T), T / 3))``.
    ar_order:
        Order of the pseudo world's autoregression, fitted by Yule-Walker:
        an integer in ``0 .. min(10 log10(T), T / 5)``, or ``"aic"`` to choose
        it by AIC in that range. The default 1 is the AR(1) of Ledoit &
        Wolf. AIC fits short moving averages better and gives narrower
        intervals on them, but it did not cover closer to the nominal level
        (docs/design.md, section 2).
    bias_correct:
        Correct the AR(1) coefficient for its small-sample bias towards zero,
        ``-(1 + 4 phi) / T``, before simulating (``ar_order=1`` only). On the
        coverage benchmark it widened intervals on persistent returns by a few
        percent and covered within Monte Carlo error of the plain AR(1)
        (docs/design.md, section 2).
    n_pseudo:
        Number of pseudo series; the coverage of each candidate has a Monte
        Carlo standard error of about ``sqrt(0.05 * 0.95 / n_pseudo)``, 1.5
        points at the default.
    n_boot:
        Resamples per pseudo series and candidate.
    seed:
        Seed or generator, for a reproducible choice.

    Cost is ``n_pseudo * len(block_lengths) * n_boot`` resamples, a few
    hundred times one interval; meant for series of up to a few thousand bars.
    """
    excess = as_returns(returns, min_obs=10) - risk_free
    if not 0.0 < confidence < 1.0:
        raise ValueError(f"confidence must be in (0, 1), got {confidence}")
    if n_pseudo < 1:
        raise ValueError(f"n_pseudo must be positive, got {n_pseudo}")
    if n_boot < 2:
        raise ValueError(f"n_boot must be at least 2, got {n_boot}")
    n = excess.size
    if block_lengths is None:
        b_max = math.ceil(min(3.0 * math.sqrt(n), n / 3.0))
        candidates = tuple(b for b in _CALIBRATION_GRID if b <= b_max)
    else:
        for b in block_lengths:
            if isinstance(b, bool) or not float(b).is_integer() or not 1 <= b < n:
                raise ValueError(f"block lengths must be integers in [1, {n - 1}], got {b!r}")
        candidates = tuple(sorted({int(b) for b in block_lengths}))
        if not candidates:
            raise ValueError("block_lengths is empty")
    max_order = _max_ar_order(n)
    if ar_order != "aic" and (
        isinstance(ar_order, (bool, str))
        or not float(ar_order).is_integer()
        or not 0 <= ar_order <= max_order
    ):
        raise ValueError(
            f"ar_order must be 'aic' or an integer in [0, {max_order}], got {ar_order!r}"
        )
    if bias_correct and ar_order != 1:
        raise ValueError(f"bias_correct needs ar_order=1, got ar_order={ar_order!r}")

    coefficients, resid, true_sharpe = _ar_pseudo_world(
        excess, ar_order if ar_order == "aic" else int(ar_order), bias_correct=bias_correct
    )
    rng = np.random.default_rng(seed)
    pseudo = _simulate_ar(coefficients, resid, float(excess.mean()), n, n_pseudo, rng)
    series_seeds = rng.integers(0, 2**63, size=n_pseudo)

    covered = np.zeros(len(candidates), dtype=np.int64)
    for x, series_seed in zip(pseudo, series_seeds, strict=True):
        sharpe = return_moments(x).sharpe
        se = sharpe_hac_standard_error(x)
        for j, b in enumerate(candidates):
            q = _studentized_quantile(
                x, sharpe, confidence, n_boot, b, np.random.default_rng(series_seed)
            )
            covered[j] += abs(sharpe - true_sharpe) <= q * se
    coverage = covered / n_pseudo
    best = int(np.argmin(np.abs(coverage - confidence)))

    plug_in = optimal_block_length(_sharpe_influence(excess), kind="circular")
    return BlockLengthCalibration(
        block_length=candidates[best],
        block_lengths=candidates,
        coverage=tuple(float(c) for c in coverage),
        confidence=confidence,
        plug_in_block_length=min(round(plug_in), n),
        ar_coefficients=tuple(float(c) for c in coefficients),
        true_sharpe=true_sharpe,
        n_pseudo=n_pseudo,
        n_boot=n_boot,
        bias_corrected=bias_correct,
    )


def sharpe_confidence_interval(
    returns: ArrayLike,
    risk_free: float = 0.0,
    *,
    confidence: float = 0.95,
    n_boot: int = 5000,
    block_length: float | str | None = None,
    method: str = "percentile",
    seed: int | np.random.Generator | None = None,
) -> SharpeInterval:
    """Block-bootstrap confidence interval for the per-period Sharpe ratio.

    ``method="percentile"`` resamples the excess returns with
    :func:`stationary_bootstrap_indices`, recomputes the Sharpe ratio of every
    resample and reports the percentile interval and the bootstrap standard
    error.

    ``method="studentized"`` is the interval of Ledoit & Wolf (2008): the
    Sharpe ratio plus or minus the HAC standard error
    (:func:`~backtest_audit.hac.sharpe_hac_standard_error`) times the
    ``confidence`` quantile of ``|t*|``, where ``t* = (SR* - SR) / se*`` comes
    from circular-block resamples and ``se*`` from their block sums. It is
    symmetric around the Sharpe ratio and covers closer to the nominal level
    on short or persistent series (docs/design.md, section 2).

    Both report the i.i.d. standard error the closed-form tools use alongside.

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
        Mean block length (percentile) or block length, rounded to an integer
        and shorter than the series (studentized). ``None`` estimates it with
        :func:`optimal_block_length`: on the returns for the stationary
        bootstrap, and with ``kind="circular"`` on the Sharpe ratio's
        influence series for the studentized interval. ``"calibrated"``
        (studentized only) chooses it with :func:`calibrated_block_length` at
        its defaults, which costs a few hundred intervals. 1 gives the i.i.d.
        bootstrap.
    method:
        ``"percentile"`` or ``"studentized"``.
    seed:
        Seed or generator, for reproducible intervals.
    """
    excess = as_returns(returns, min_obs=10) - risk_free
    if not 0.0 < confidence < 1.0:
        raise ValueError(f"confidence must be in (0, 1), got {confidence}")
    if n_boot < 2:
        raise ValueError(f"n_boot must be at least 2, got {n_boot}")
    if method not in ("percentile", "studentized"):
        raise ValueError(f"method must be 'percentile' or 'studentized', got {method!r}")
    if isinstance(block_length, str) and (block_length != "calibrated" or method != "studentized"):
        raise ValueError(
            "block_length must be a number, None or 'calibrated' (studentized only), "
            f"got {block_length!r}"
        )
    moments = return_moments(excess)
    rng = np.random.default_rng(seed)
    choice = "plug_in" if block_length is None else "given"

    b: float
    if method == "percentile":
        b = optimal_block_length(excess) if block_length is None else float(block_length)
        lower, upper, se = _percentile_interval(excess, confidence, n_boot, b, rng)
    else:
        if block_length == "calibrated":
            b = calibrated_block_length(excess, confidence=confidence, seed=rng).block_length
            choice = "calibrated"
        elif block_length is None:
            b = optimal_block_length(_sharpe_influence(excess), kind="circular")
        else:
            b = float(block_length)
        if not (b >= 1.0 and math.isfinite(b)):
            raise ValueError(f"block_length must be finite and >= 1, got {b}")
        b = round(b)
        if b >= excess.size:
            # Every resample would be a rotation of the series, with its Sharpe
            # ratio and an influence sum of zero: t* is 0 / 0.
            raise ValueError(
                f"block_length must be shorter than the series ({excess.size} bars) "
                f"for the studentized interval, got {b}"
            )
        q = _studentized_quantile(excess, moments.sharpe, confidence, n_boot, int(b), rng)
        se = sharpe_hac_standard_error(excess)
        lower, upper = moments.sharpe - q * se, moments.sharpe + q * se

    return SharpeInterval(
        sharpe=moments.sharpe,
        lower=lower,
        upper=upper,
        confidence=confidence,
        standard_error=se,
        iid_standard_error=sharpe_standard_error(
            moments.sharpe, excess.size, skew=moments.skew, kurtosis=moments.kurtosis
        ),
        block_length=float(b),
        n_boot=n_boot,
        method=method,
        block_length_choice=choice,
    )
