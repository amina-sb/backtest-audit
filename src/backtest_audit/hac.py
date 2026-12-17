"""Heteroskedasticity and autocorrelation consistent (HAC) standard errors.

The long-run variance of a series, ``sum_k Gamma(k)``, is what the variance of
its mean converges to (times ``T``) when the observations are dependent. It is
estimated here with the quadratic-spectral kernel and the AR(1) plug-in
bandwidth of Andrews (1991), optionally after AR(1) prewhitening (Andrews &
Monahan 1992). Ledoit & Wolf (2008) prewhiten for Sharpe ratios; here it is
opt-in, because it overstates the error of overlapping returns.

:func:`sharpe_hac_standard_error` applies it to the Sharpe ratio through the
delta method.

References
----------
Andrews, D. W. K. (1991). "Heteroskedasticity and Autocorrelation Consistent
Covariance Matrix Estimation." Econometrica 59(3).

Andrews, D. W. K. and Monahan, J. C. (1992). "An Improved Heteroskedasticity
and Autocorrelation Consistent Covariance Matrix Estimator." Econometrica 60(4).

Ledoit, O. and Wolf, M. (2008). "Robust Performance Hypothesis Testing with the
Sharpe Ratio." Journal of Empirical Finance 15(5).
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import ArrayLike, NDArray

from backtest_audit.stats import as_returns

__all__ = [
    "andrews_bandwidth",
    "long_run_variance",
    "quadratic_spectral_kernel",
    "sharpe_hac_standard_error",
]

# Andrews (1991), eq. (6.2): S_T = 1.3221 (alpha(2) T)^(1/5) for the QS kernel.
_QS_CONSTANT = 1.3221
# Andrews & Monahan (1992): prewhitening coefficients are capped at 0.97 in
# absolute value, so that recoloring cannot divide by (almost) zero. The same
# cap keeps the plug-in bandwidth finite.
_MAX_AR1 = 0.97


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
    series: ArrayLike, *, prewhiten: bool = False, bandwidth: float | None = None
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
        residuals). ``None`` estimates it with :func:`andrews_bandwidth`, on the
        residuals when prewhitening.

    Returns
    -------
    float
        Estimated long-run variance; ``T`` times the variance of the mean.
        Always non-negative, as the QS kernel is positive definite.
    """
    x = as_returns(series, min_obs=3, name="series")
    if bandwidth is not None and not (bandwidth >= 0.0 and math.isfinite(bandwidth)):
        raise ValueError(f"bandwidth must be finite and non-negative, got {bandwidth}")
    if not prewhiten:
        bw = andrews_bandwidth(x) if bandwidth is None else bandwidth
        return _kernel_long_run_variance(x, bw)

    a = _ar1_coefficient(x)
    a = min(max(a, -_MAX_AR1), _MAX_AR1)
    resid = (x[1:] - x[1:].mean()) - a * (x[:-1] - x[:-1].mean())
    if np.ptp(resid) == 0.0:
        # The AR(1) explains the series exactly: every kernel estimate is 0.
        return 0.0
    bw = andrews_bandwidth(resid) if bandwidth is None else bandwidth
    # The kernel divides by the T - 1 residuals; rescale to a divisor of T,
    # as for the series itself.
    resid_lrv = _kernel_long_run_variance(resid, bw) * resid.size / x.size
    return resid_lrv / (1.0 - a) ** 2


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
    returns: ArrayLike, risk_free: float = 0.0, *, prewhiten: bool = False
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
    """
    excess = as_returns(returns, min_obs=10) - risk_free
    if np.ptp(excess) == 0.0:
        raise ValueError("returns have zero variance: the Sharpe ratio is undefined")
    z = _sharpe_influence(excess)
    return math.sqrt(long_run_variance(z, prewhiten=prewhiten) / excess.size)
