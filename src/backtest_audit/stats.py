"""Descriptive statistics for strategy return series.

All Sharpe ratios in this package are *per-period* and *non-annualised* unless
a function says otherwise: if you pass daily returns you get a daily Sharpe
ratio. This is the convention used by the published formulas (Lo 2002;
Bailey & Lopez de Prado 2012, 2014), which express the estimation error of the
Sharpe ratio in terms of the number of observations ``T`` of the same
frequency. Use :func:`annualize_sharpe` only for display.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

__all__ = [
    "ReturnMoments",
    "annualize_sharpe",
    "as_returns",
    "deannualize_sharpe",
    "return_moments",
    "sharpe_ratio",
]


def as_returns(
    returns: ArrayLike, *, min_obs: int = 2, name: str = "returns"
) -> NDArray[np.float64]:
    """Validate and convert a 1-D return series to a float array.

    Parameters
    ----------
    returns:
        Any 1-D array-like of periodic (simple or log) returns, e.g. a list,
        NumPy array or pandas Series.
    min_obs:
        Minimum number of observations required.
    name:
        Name used in error messages.

    Raises
    ------
    ValueError
        If the input is not 1-D, contains non-finite values, or is too short.
    """
    arr = np.asarray(returns, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be 1-D, got shape {arr.shape}")
    if arr.size < min_obs:
        raise ValueError(f"{name} needs at least {min_obs} observations, got {arr.size}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains NaN or infinite values; clean them first")
    return arr


def sharpe_ratio(returns: ArrayLike, risk_free: float = 0.0, *, ddof: int = 1) -> float:
    """Per-period Sharpe ratio ``mean(r - rf) / std(r - rf)``.

    Parameters
    ----------
    returns:
        1-D periodic returns.
    risk_free:
        Per-period risk-free rate (or benchmark return) subtracted from every
        observation.
    ddof:
        Delta degrees of freedom for the standard deviation (1 = sample std).

    Returns
    -------
    float
        The non-annualised Sharpe ratio. Returns ``nan`` when the excess
        returns have zero variance.
    """
    excess = as_returns(returns) - risk_free
    sd = float(np.std(excess, ddof=ddof))
    if sd == 0.0:
        return float("nan")
    return float(np.mean(excess) / sd)


@dataclass(frozen=True)
class ReturnMoments:
    """Moments of a return series needed by the Sharpe-ratio inference tools.

    Attributes
    ----------
    n_obs:
        Number of observations ``T``.
    sharpe:
        Per-period Sharpe ratio (sample standard deviation, ``ddof=1``).
    skew:
        Sample skewness ``gamma_3`` (biased, population-moment estimator).
    kurtosis:
        Sample *non-excess* (Pearson) kurtosis ``gamma_4``; equals 3 for a
        normal distribution.
    """

    n_obs: int
    sharpe: float
    skew: float
    kurtosis: float


def return_moments(returns: ArrayLike, risk_free: float = 0.0) -> ReturnMoments:
    """Compute ``T``, Sharpe ratio, skewness and (non-excess) kurtosis.

    The skewness and kurtosis use the plain moment estimators
    ``m3 / m2**1.5`` and ``m4 / m2**2`` (``m_k`` = k-th central moment), which
    is what the probabilistic and deflated Sharpe ratio papers use.
    """
    excess = as_returns(returns, min_obs=3) - risk_free
    centered = excess - excess.mean()
    m2 = float(np.mean(centered**2))
    if m2 == 0.0:
        raise ValueError("returns have zero variance; Sharpe ratio is undefined")
    m3 = float(np.mean(centered**3))
    m4 = float(np.mean(centered**4))
    return ReturnMoments(
        n_obs=int(excess.size),
        sharpe=sharpe_ratio(excess),
        skew=m3 / m2**1.5,
        kurtosis=m4 / m2**2,
    )


def annualize_sharpe(sharpe: float, periods_per_year: float = 252.0) -> float:
    """Scale a per-period Sharpe ratio to annual units (``sr * sqrt(k)``).

    This assumes i.i.d. returns; it is meant for reporting only.
    """
    if periods_per_year <= 0:
        raise ValueError("periods_per_year must be positive")
    return float(sharpe * np.sqrt(periods_per_year))


def deannualize_sharpe(sharpe: float, periods_per_year: float = 252.0) -> float:
    """Inverse of :func:`annualize_sharpe` (``sr / sqrt(k)``)."""
    if periods_per_year <= 0:
        raise ValueError("periods_per_year must be positive")
    return float(sharpe / np.sqrt(periods_per_year))
