"""Heteroskedasticity and autocorrelation consistent (HAC) standard errors.

The long-run variance of a series, ``sum_k Gamma(k)``, is what the variance of
its mean converges to (times ``T``) when the observations are dependent. It is
estimated here with the quadratic-spectral kernel and the AR(1) plug-in
bandwidth of Andrews (1991) or the nonparametric bandwidth of Newey & West
(1994), optionally after AR(1) prewhitening (Andrews & Monahan 1992). Ledoit
& Wolf (2008) prewhiten for Sharpe ratios; here it is opt-in, because it
overstates the error of overlapping returns.

:func:`sharpe_hac_standard_error` applies it to the Sharpe ratio through the
delta method. :func:`long_run_correlation` estimates the long-run correlation of
several return series, which is the correlation of their Sharpe ratios under
the null; with ``max_lag`` it first aligns configurations that are lagged
copies of each other (:func:`lead_lag_offsets`).

References
----------
Andrews, D. W. K. (1991). "Heteroskedasticity and Autocorrelation Consistent
Covariance Matrix Estimation." Econometrica 59(3).

Andrews, D. W. K. and Monahan, J. C. (1992). "An Improved Heteroskedasticity
and Autocorrelation Consistent Covariance Matrix Estimator." Econometrica 60(4).

Newey, W. K. and West, K. D. (1994). "Automatic Lag Selection in Covariance
Matrix Estimation." Review of Economic Studies 61(4).

Ledoit, O. and Wolf, M. (2008). "Robust Performance Hypothesis Testing with the
Sharpe Ratio." Journal of Empirical Finance 15(5).
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import breadth_first_order, connected_components, minimum_spanning_tree
from scipy.special import ndtri

from backtest_audit.stats import as_returns

__all__ = [
    "andrews_bandwidth",
    "lead_lag_offsets",
    "long_run_correlation",
    "long_run_variance",
    "multivariate_bandwidth",
    "newey_west_bandwidth",
    "quadratic_spectral_kernel",
    "sharpe_hac_standard_error",
]

# Andrews (1991), eq. (6.2): S_T = 1.3221 (alpha(2) T)^(1/5) for the QS kernel.
_QS_CONSTANT = 1.3221
# Andrews & Monahan (1992): prewhitening coefficients are capped at 0.97 in
# absolute value, so that recoloring cannot divide by (almost) zero. The same
# cap keeps the plug-in bandwidth finite.
_MAX_AR1 = 0.97
# Pilot truncation of the Newey-West and multivariate bandwidths: n = 4 (T / 100)^(2/25), the
# growth rate Newey & West (1994) derive for the QS kernel; 4 lags at T = 1,000.
_PILOT_CONSTANT = 4.0
# Pilot truncation of the univariate Newey-West bandwidth: n = 12 (T / 100)^(2/9),
# the faster growth rate Newey & West give for the Bartlett kernel; 20 lags at
# T = 1,000. The QS pilot above is too short for 20-bar overlapping returns and
# for persistent volatility (docs/design.md, section 2).
_LONG_PILOT_CONSTANT = 12.0
# Two-sided level at which the largest cross-correlation of a pair over lags
# -L..L counts as a relation, Bonferroni-corrected for the 2L + 1 lags searched.
_LAG_ALPHA = 0.01


def quadratic_spectral_kernel(x: ArrayLike) -> NDArray[np.float64]:
    """Quadratic-spectral kernel ``k(x) = 3 / z^2 (sin(z) / z - cos(z))``, ``z = 6 pi x / 5``.

    ``k(0) = 1``. The kernel is positive up to ``|x|`` of about 0.95, then
    oscillates with a decaying amplitude; it has no finite support.
    """
    x = np.asarray(x, dtype=np.float64)
    out = np.ones_like(x)
    # Near 0 the closed form cancels to about z^2 / 3; below |x| = 0.02 the
    # Taylor series is used instead, whose next term is under 1e-15 there.
    small = np.abs(x) < 0.02
    z = 6.0 * np.pi * x[~small] / 5.0
    out[~small] = 3.0 / z**2 * (np.sin(z) / z - np.cos(z))
    z2 = (6.0 * np.pi * x[small] / 5.0) ** 2
    out[small] = 1.0 - z2 / 10.0 + z2**2 / 280.0 - z2**3 / 15120.0
    return out


def _ar1_coefficient(x: NDArray[np.float64]) -> float:
    """OLS slope of ``x_t`` on a constant and ``x_{t-1}``."""
    lag = x[:-1] - x[:-1].mean()
    lead = x[1:] - x[1:].mean()
    lag_ss = float(lag @ lag)
    if not lag_ss > 0.0:
        raise ValueError("cannot fit an AR(1): the series is constant")
    return float(lag @ lead) / lag_ss


def andrews_bandwidth(series: ArrayLike) -> float:
    """Andrews' (1991) AR(1) plug-in bandwidth for the quadratic-spectral kernel.

    Fits ``x_t = c + rho x_{t-1} + e_t`` and returns
    ``1.3221 (alpha T)^(1/5)`` with ``alpha = 4 rho^2 / (1 - rho)^4``, the
    bandwidth that minimises the asymptotic MSE of the long-run variance if the
    series were AR(1). ``rho`` is capped at 0.97 in absolute value, like the
    prewhitening coefficient: the OLS estimate can exceed 1 on short, highly
    persistent series, where the formula has no value.
    """
    x = as_returns(series, min_obs=3, name="series")
    rho = _ar1_coefficient(x)
    rho = min(max(rho, -_MAX_AR1), _MAX_AR1)
    alpha = 4.0 * rho**2 / (1.0 - rho) ** 4
    return _QS_CONSTANT * (alpha * x.size) ** 0.2


# The Andrews bandwidth at |rho| = 0.97: alpha = 4 rho^2 / (1 - rho)^4.
_MAX_ALPHA = 4.0 * _MAX_AR1**2 / (1.0 - _MAX_AR1) ** 4


def _pilot_lags(n_obs: int) -> int:
    return min(int(_PILOT_CONSTANT * (n_obs / 100.0) ** (2.0 / 25.0)), n_obs - 1)


def _long_pilot_lags(n_obs: int) -> int:
    return min(int(_LONG_PILOT_CONSTANT * (n_obs / 100.0) ** (2.0 / 9.0)), n_obs - 1)


def newey_west_bandwidth(series: ArrayLike, *, pilot_lags: int | None = None) -> float:
    """Newey & West's (1994) nonparametric bandwidth for the quadratic-spectral kernel.

    Estimates ``alpha = (s2 / s0)^2`` from truncated sums of the sample
    autocovariances, ``s0 = sum_|j|<=n sigma_j`` and
    ``s2 = sum_|j|<=n j^2 sigma_j``, and returns ``1.3221 (alpha T)^(1/5)``.
    Unlike :func:`andrews_bandwidth` it assumes no model for the series, so
    autocorrelation that decays more slowly than an AR(1) fitted at lag one
    (squared returns under GARCH) still lengthens the bandwidth; the price is
    a noisier bandwidth (docs/design.md, section 2).

    ``pilot_lags`` is the truncation ``n``. The default,
    ``floor(12 (T / 100)^(2/9))`` (20 lags at ``T = 1,000``), is longer than
    Newey & West's ``floor(4 (T / 100)^(2/25))`` for this kernel (4 lags),
    which leaves the error of 20-bar overlapping returns 28% low at
    ``T = 1,000`` and recovers little of the GARCH gap; pass that value to
    reproduce their rule exactly. The bandwidth is
    capped at the Andrews bandwidth of an AR(1) with coefficient 0.97, and is
    0 when ``s0`` is not positive (the pilot sums cancel).
    """
    x = as_returns(series, min_obs=3, name="series")
    t = x.size
    if pilot_lags is None:
        n = _long_pilot_lags(t)
    elif (
        isinstance(pilot_lags, (int, np.integer))
        and not isinstance(pilot_lags, bool)
        and 1 <= pilot_lags < t
    ):
        n = int(pilot_lags)
    else:
        raise ValueError(f"pilot_lags must be an integer in [1, {t - 1}], got {pilot_lags!r}")
    if np.ptp(x) == 0.0:
        raise ValueError("cannot estimate a bandwidth: the series is constant")
    sigma = _autocovariances(x - x.mean())[: n + 1]
    j = np.arange(1, n + 1)
    s0 = float(sigma[0] + 2.0 * sigma[1:].sum())
    s2 = float(2.0 * (j * j) @ sigma[1:])
    if not s0 > 0.0:
        return 0.0
    alpha = min((s2 / s0) ** 2, _MAX_ALPHA)
    return _QS_CONSTANT * (alpha * t) ** 0.2


_BANDWIDTH_RULES = ("andrews", "newey_west")
BandwidthRule = float | str | None


def _check_bandwidth(bandwidth: BandwidthRule) -> None:
    if bandwidth is None or bandwidth in _BANDWIDTH_RULES:
        return
    if isinstance(bandwidth, str) or not (bandwidth >= 0.0 and math.isfinite(bandwidth)):
        raise ValueError(
            "bandwidth must be finite and non-negative, 'andrews' or 'newey_west', "
            f"got {bandwidth!r}"
        )


def _bandwidth(x: NDArray[np.float64], bandwidth: BandwidthRule) -> float:
    if bandwidth is None or bandwidth == "andrews":
        return andrews_bandwidth(x)
    if bandwidth == "newey_west":
        return newey_west_bandwidth(x)
    return float(bandwidth)


def _autocovariances(d: NDArray[np.float64]) -> NDArray[np.float64]:
    """All sample autocovariances (divisor ``T``) of a centered series, via the FFT."""
    n = d.size
    f = np.fft.rfft(d, 2 * n)
    return np.fft.irfft(f.real**2 + f.imag**2, 2 * n)[:n] / n


def _kernel_long_run_variance(x: NDArray[np.float64], bandwidth: float) -> float:
    r = _autocovariances(x - x.mean())
    if bandwidth == 0.0:
        return float(r[0])
    w = quadratic_spectral_kernel(np.arange(1, x.size) / bandwidth)
    return float(r[0] + 2.0 * (w @ r[1:]))


def long_run_variance(
    series: ArrayLike, *, prewhiten: bool = False, bandwidth: BandwidthRule = None
) -> float:
    """Kernel estimate of the long-run variance ``sum_k Gamma(k)`` of a series.

    Uses the quadratic-spectral kernel over all lags, with autocovariances
    divided by ``T``. With ``prewhiten=True`` an AR(1) is fitted first, the
    kernel is applied to its residuals and the result is recolored by
    ``1 / (1 - a)^2`` (Andrews & Monahan 1992), with ``|a|`` capped at 0.97.

    Parameters
    ----------
    series:
        1-D series of at least 3 values, without NaN.
    prewhiten:
        Fit and remove an AR(1) before applying the kernel. Removes most of the
        downward bias for AR-like series, but overstates the long-run variance
        of moving averages (overlapping returns) by a third or more, because the
        bandwidth chosen on the residuals is too short to see their negative
        autocorrelation at the window length (docs/design.md, section 2).
    bandwidth:
        Kernel bandwidth (0 gives the variance of the series or of its
        residuals), or the rule that estimates it, on the residuals when
        prewhitening: ``"andrews"`` (:func:`andrews_bandwidth`, also ``None``)
        or ``"newey_west"`` (:func:`newey_west_bandwidth`).

    Returns
    -------
    float
        Estimated long-run variance; ``T`` times the variance of the mean.
        Always non-negative, as the QS kernel is positive definite.
    """
    x = as_returns(series, min_obs=3, name="series")
    _check_bandwidth(bandwidth)
    if not prewhiten:
        return _kernel_long_run_variance(x, _bandwidth(x, bandwidth))

    a = _ar1_coefficient(x)
    a = min(max(a, -_MAX_AR1), _MAX_AR1)
    resid = (x[1:] - x[1:].mean()) - a * (x[:-1] - x[:-1].mean())
    if np.ptp(resid) == 0.0:
        # The AR(1) explains the series exactly: every kernel estimate is 0.
        return 0.0
    bw = _bandwidth(resid, bandwidth)
    # The kernel divides by the T - 1 residuals; rescale to a divisor of T,
    # as for the series itself.
    resid_lrv = _kernel_long_run_variance(resid, bw) * resid.size / x.size
    return resid_lrv / (1.0 - a) ** 2


def _validated_matrix(trial_returns: ArrayLike) -> NDArray[np.float64]:
    m = np.asarray(trial_returns, dtype=np.float64)
    if m.ndim != 2 or m.shape[1] < 2:
        raise ValueError("trial_returns must be 2-D (T, N) with at least 2 columns")
    if m.shape[0] < 3:
        raise ValueError(f"need at least 3 observations, got {m.shape[0]}")
    if not np.all(np.isfinite(m)):
        raise ValueError("trial_returns contains NaN or infinite values")
    if np.any(np.ptp(m, axis=0) == 0.0):
        raise ValueError("at least one trial has zero variance")
    return m


def _kernel_long_run_covariance(
    x: NDArray[np.float64], bandwidth: float, offsets: NDArray[np.int64] | None = None
) -> NDArray[np.float64]:
    """``sum_j k(j / b) Gamma(j)`` over all lags of centered columns, divisor ``T``.

    Computed in the frequency domain: with the columns zero-padded to ``L = 2T``,
    every lag up to ``T - 1`` appears once in the circular cross-correlations,
    and the weighted sum over lags is ``Re(F^H diag(K) F) / (L T)``, with ``F``
    the DFT of the columns and ``K`` that of the circular lag weights. One
    ``(N, T) x (T, N)`` product instead of ``T`` of them.

    With ``offsets`` each column ``a`` is first advanced by ``offsets[a]`` bars
    (a phase factor on its DFT), so the ``(a, b)`` element becomes
    ``sum_i k((i - d_a + d_b) / b) Gamma(i)_ab``: the kernel is centred on the
    lag between the two columns instead of on 0. The padding grows by the
    spread of the offsets so that no lag wraps around.
    """
    t = x.shape[0]
    spread = 0 if offsets is None else int(offsets.max() - offsets.min())
    half = t + spread
    size = 2 * half
    f = np.fft.rfft(x, size, axis=0)
    if offsets is not None and spread > 0:
        frequency = 2.0 * np.pi * np.arange(f.shape[0]) / size
        f = f * np.exp(1j * np.outer(frequency, offsets))
    weights = np.zeros(size)
    weights[0] = 1.0
    if bandwidth > 0.0:
        k = quadratic_spectral_kernel(np.arange(1, half) / bandwidth)
        weights[1:half] = k
        weights[size - half + 1 :] = k[::-1]
    spectral = np.fft.rfft(weights).real
    # rfft keeps frequencies 0..L/2; the others are complex conjugates and
    # count twice in the full sum.
    spectral[1:-1] *= 2.0
    cov = (f.conj().T @ (f * spectral[:, None])).real / (size * t)
    result: NDArray[np.float64] = 0.5 * (cov + cov.T)
    return result


def multivariate_bandwidth(trial_returns: ArrayLike) -> float:
    """Data-driven QS bandwidth for the long-run covariance of several series.

    Andrews' (1991) plug-in ``1.3221 (alpha T)^(1/5)`` with ``alpha`` weighting
    every element of the covariance matrix of the standardised columns equally,

    ``alpha = 2 sum_ab S2_ab^2 / ((tr S0)^2 + sum_ab S0_ab^2)``,

    where ``S0 = sum_|j|<=n Gamma(j)`` and ``S2 = sum_|j|<=n j^2 Gamma(j)`` are
    truncated sums of sample autocovariances (Newey & West 1994), with
    ``n = floor(4 (T / 100)^(2/25))``. Cross-covariances enter ``S2``, so a
    lead-lag relation between columns lengthens the bandwidth even when no
    column is autocorrelated, which a plug-in fitted column by column would
    miss. For one series this is Newey & West's ``(s2 / s0)^2``.

    On white noise the sampling error of ``S2`` keeps the bandwidth near 5-7
    bars instead of 0; docs/design.md, section 2, measures what that costs.
    """
    m = _validated_matrix(trial_returns)
    t = m.shape[0]
    z = (m - m.mean(axis=0)) / m.std(axis=0)
    n_lags = _pilot_lags(t)
    s0 = z.T @ z / t
    s2 = np.zeros_like(s0)
    for j in range(1, n_lags + 1):
        g = z[j:].T @ z[:-j] / t
        g += g.T
        s0 += g
        s2 += j * j * g
    denominator = float(np.trace(s0) ** 2 + np.sum(s0 * s0))
    if not denominator > 0.0:
        return 0.0
    alpha = 2.0 * float(np.sum(s2 * s2)) / denominator
    return float(_QS_CONSTANT * (alpha * t) ** 0.2)


def _validated_max_lag(max_lag: int, n_obs: int, name: str = "max_lag") -> int:
    if isinstance(max_lag, bool) or not isinstance(max_lag, (int, np.integer)):
        raise TypeError(f"{name} must be an integer, got {max_lag!r}")
    if not 0 <= max_lag < n_obs / 2:
        raise ValueError(f"{name} must be in [0, T / 2) = [0, {n_obs / 2:g}), got {max_lag}")
    return int(max_lag)


def _lag_scan(
    z: NDArray[np.float64], max_lag: int
) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
    """Largest absolute cross-correlation of each pair over lags ``-L..L``, and its lag.

    ``lag[a, b] = l`` maximises ``|Cov(z_a,t+l, z_b,t)|`` (divisor ``T``) for
    standardised columns; ties go to the smaller ``|l|``, so lag 0 wins them.
    """
    t, n = z.shape
    best = np.abs(z.T @ z) / t
    lag = np.zeros((n, n), dtype=np.int64)
    for j in range(1, max_lag + 1):
        g = z[j:].T @ z[:-j] / t
        # g[a, b] is the cross-covariance at lag +j and g.T[a, b] the one at -j.
        for signed, gamma in ((j, np.abs(g)), (-j, np.abs(g.T))):
            better = gamma > best
            best[better] = gamma[better]
            lag[better] = signed
    return best, lag


def lead_lag_offsets(trial_returns: ArrayLike, max_lag: int) -> NDArray[np.int64]:
    """Per-column delays that line up configurations which are lagged copies.

    For every pair of columns the lag ``l`` in ``-max_lag..max_lag`` with the
    largest absolute cross-correlation is found; pairs whose largest value is
    significant at 1% (normal approximation, Bonferroni over the ``2 max_lag + 1``
    lags searched) are related. The related pairs form a graph, and in each of
    its connected components offsets are propagated along a maximum spanning
    tree on the absolute cross-correlations, so that the strongest relations
    are matched exactly when several pairs disagree.

    The offsets are relative delays: if column ``b`` is column ``a`` traded
    ``k`` bars later (``r_b,t = r_a,t-k``), ``offsets[b] - offsets[a] = k``. The
    earliest column of each component has offset 0, and columns related to no
    other have offset 0 (docs/design.md, section 2, "Lagged configurations").

    Parameters
    ----------
    trial_returns:
        ``(T, N)`` periodic returns, one column per configuration (a pandas
        DataFrame works), at least 3 rows and 2 columns, without NaN.
    max_lag:
        Longest delay between two configurations to look for, in bars; less than
        ``T / 2``. 0 returns all zeros.
    """
    m = _validated_matrix(trial_returns)
    t, n = m.shape
    max_lag = _validated_max_lag(max_lag, t)
    offsets = np.zeros(n, dtype=np.int64)
    if max_lag == 0:
        return offsets
    z = (m - m.mean(axis=0)) / m.std(axis=0)
    best, lag = _lag_scan(z, max_lag)
    threshold = float(ndtri(1.0 - _LAG_ALPHA / (2.0 * (2 * max_lag + 1)))) / math.sqrt(t)
    a, b = np.nonzero(np.triu(best > threshold, 1))
    if a.size == 0:
        return offsets
    # |correlations| are at most 1, so 2 - |r| is a positive edge weight (zeros
    # would read as missing edges) and its minimum spanning tree is the maximum
    # spanning tree on |r|.
    graph = coo_matrix((2.0 - best[a, b], (a, b)), shape=(n, n)).tocsr()
    tree = minimum_spanning_tree(graph)
    tree = (tree + tree.T).tocsr()
    n_components, labels = connected_components(tree, directed=False)
    for component in range(n_components):
        members = np.flatnonzero(labels == component)
        if members.size == 1:
            continue
        order, parent = breadth_first_order(
            tree, int(members[0]), directed=False, return_predecessors=True
        )
        for v in order[1:]:
            p = parent[v]
            # lag[p, v] = l means r_p,t+l moves with r_v,t: v is p delayed by -l.
            offsets[v] = offsets[p] - lag[p, v]
        offsets[members] -= offsets[members].min()
    return offsets


def long_run_correlation(
    trial_returns: ArrayLike, *, bandwidth: float | None = None, max_lag: int = 0
) -> NDArray[np.float64]:
    """Long-run correlation matrix of the columns of ``trial_returns``.

    The kernel estimate of ``Omega = sum_k Gamma(k)`` for the centered columns
    (quadratic-spectral kernel over all lags, autocovariances divided by ``T``,
    as in :func:`long_run_variance`), scaled to a unit diagonal. Under the null
    that no column has skill, the influence series of each Sharpe ratio is its
    centered return divided by its volatility, so this is the asymptotic
    correlation of the Sharpe ratios. It differs from the correlation of the
    per-bar returns when the columns are autocorrelated or related at a lag:
    a column and a copy shifted by one bar are uncorrelated bar by bar, but
    their Sharpe ratios are almost the same (docs/design.md, section 2).

    Parameters
    ----------
    trial_returns:
        ``(T, N)`` periodic returns, one column per configuration (a pandas
        DataFrame works), at least 3 rows and 2 columns, without NaN.
    bandwidth:
        Kernel bandwidth in bars. 0 gives the correlation of the per-bar returns.
        ``None`` estimates one for all pairs with :func:`multivariate_bandwidth`.
    max_lag:
        Longest delay between configurations to align, in bars (less than
        ``T / 2``). With a positive value the columns are first shifted by
        :func:`lead_lag_offsets`, so that the kernel of each pair is centred on
        the lag between them; a copy traded ``k`` bars later then has a
        long-run correlation near 1 for any ``k <= max_lag``, where the
        unaligned estimate down-weights it by the kernel at ``k / bandwidth``.
        Positive semi-definiteness is the same as without alignment
        (docs/design.md, section 2, "Lagged configurations").
    """
    m = _validated_matrix(trial_returns)
    max_lag = _validated_max_lag(max_lag, m.shape[0])
    if bandwidth is None:
        bandwidth = multivariate_bandwidth(m)
    elif not (bandwidth >= 0.0 and math.isfinite(bandwidth)):
        raise ValueError(f"bandwidth must be finite and non-negative, got {bandwidth}")
    offsets = lead_lag_offsets(m, max_lag) if max_lag > 0 else None
    cov = _kernel_long_run_covariance(m - m.mean(axis=0), bandwidth, offsets)
    variance = np.diag(cov)
    if not np.all(variance > 0.0):
        bad = int(np.argmin(variance))
        raise ValueError(f"the long-run variance of column {bad} is not positive")
    scale = 1.0 / np.sqrt(variance)
    corr: NDArray[np.float64] = cov * np.outer(scale, scale)
    np.fill_diagonal(corr, 1.0)
    return corr


def _sharpe_influence(x: NDArray[np.float64]) -> NDArray[np.float64]:
    """Delta-method influence series of the Sharpe ratio along the last axis.

    With ``m1 = mean(x)``, ``m2 = mean(x^2)`` and ``v = m2 - m1^2``, the Sharpe
    ratio is ``f(m1, m2) = m1 / sqrt(v)`` and

    ``z_t = m2 / v^(3/2) (x_t - m1) - m1 / (2 v^(3/2)) (x_t^2 - m2)``,

    so that ``Var[SR] ~ LRV(z) / T`` (Ledoit & Wolf 2008, section 3.1).
    """
    m1 = x.mean(axis=-1, keepdims=True)
    d = x - m1
    # Centered, so that a mean far from zero does not cancel the variance away.
    v = (d * d).mean(axis=-1, keepdims=True)
    m2 = v + m1 * m1
    if not np.all(v > 0.0):
        raise ValueError("zero variance: the Sharpe ratio is undefined")
    scale = v**-1.5
    result: NDArray[np.float64] = scale * (m2 * d - 0.5 * m1 * (x * x - m2))
    return result


def sharpe_hac_standard_error(
    returns: ArrayLike,
    risk_free: float = 0.0,
    *,
    prewhiten: bool = False,
    bandwidth: BandwidthRule = None,
) -> float:
    """HAC standard error of the per-period Sharpe ratio (Ledoit & Wolf 2008).

    The delta-method variance ``grad' Psi grad / T`` of the Sharpe ratio as a
    function of the first two moments, with ``Psi`` the long-run covariance of
    ``(x_t, x_t^2)``. It is computed as the :func:`long_run_variance` of the
    scalar influence series ``z_t = grad' (x_t - m1, x_t^2 - m2)``, which is the
    same quantity for any fixed bandwidth and lets the bandwidth be chosen for
    the Sharpe ratio itself (docs/design.md, section 2).

    For i.i.d. normal returns it converges to Lo's ``sqrt((1 + SR^2 / 2) / T)``;
    autocorrelation and volatility clustering enter through ``Psi``.

    Parameters
    ----------
    returns:
        1-D periodic returns, at least 10, without NaN.
    risk_free:
        Per-period risk-free rate subtracted from every observation.
    prewhiten:
        AR(1) prewhitening of the influence series, as in Ledoit & Wolf; see
        :func:`long_run_variance` for when it helps.
    bandwidth:
        Bandwidth or bandwidth rule for the influence series, as in
        :func:`long_run_variance`. ``"newey_west"`` sees part of the slowly
        decaying autocorrelation that persistent volatility puts into the
        variance term at large per-period Sharpe ratios, which the default
        AR(1) plug-in misses (docs/design.md, section 2).
    """
    excess = as_returns(returns, min_obs=10) - risk_free
    if np.ptp(excess) == 0.0:
        raise ValueError("returns have zero variance: the Sharpe ratio is undefined")
    z = _sharpe_influence(excess)
    lrv = long_run_variance(z, prewhiten=prewhiten, bandwidth=bandwidth)
    return math.sqrt(lrv / excess.size)
