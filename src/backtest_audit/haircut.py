"""Multiple-testing haircuts for Sharpe ratios.

When many strategies are tested, the p-value of the best one has to be
adjusted for the number of tests. Following Harvey & Liu (2015), each Sharpe
ratio is turned into a t-statistic ``t = SR * sqrt(T)`` (or ``SR / se`` with a
standard error ``se`` that accounts for autocorrelation), its p-value is
adjusted with a family-wise or false-discovery-rate procedure, and the
adjusted p-value is mapped back to a *haircut Sharpe ratio* - the Sharpe ratio
that would have the adjusted p-value as a single test.

Supported adjustments:

* ``"bonferroni"`` - family-wise error rate, ``min(M p, 1)``
* ``"sidak"`` - family-wise error rate under independence, ``1 - (1 - p)^M``
* ``"holm"`` - step-down family-wise error rate (Holm 1979)
* ``"bhy"`` - false discovery rate under arbitrary dependence
  (Benjamini & Yekutieli 2001), the method Harvey & Liu recommend
* ``"bh"`` - false discovery rate under independence (Benjamini & Hochberg 1995)

References
----------
Harvey, C. R. and Liu, Y. (2015). "Backtesting." Journal of Portfolio
Management 42(1).

Benjamini, Y. and Yekutieli, D. (2001). "The Control of the False Discovery
Rate in Multiple Testing under Dependency." Annals of Statistics 29(4).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.stats import norm

__all__ = [
    "HaircutMethod",
    "HaircutResult",
    "adjust_pvalues",
    "haircut_sharpe_ratios",
    "sharpe_pvalues",
]

HaircutMethod = Literal["bonferroni", "sidak", "holm", "bh", "bhy"]
_METHODS = ("bonferroni", "sidak", "holm", "bh", "bhy")


def _standard_errors(
    sr: NDArray[np.float64], n_obs: int, standard_errors: ArrayLike | None
) -> NDArray[np.float64]:
    if n_obs < 2:
        raise ValueError("n_obs must be at least 2")
    if not np.all(np.isfinite(sr)):
        raise ValueError("sharpes contains NaN or infinite values")
    if standard_errors is None:
        return np.full(sr.shape, 1.0 / np.sqrt(n_obs))
    se = np.broadcast_to(np.asarray(standard_errors, dtype=np.float64), sr.shape)
    if not np.all((se > 0) & np.isfinite(se)):
        raise ValueError("standard_errors must be positive and finite")
    return se


def sharpe_pvalues(
    sharpes: ArrayLike,
    n_obs: int,
    *,
    two_sided: bool = True,
    standard_errors: ArrayLike | None = None,
) -> NDArray[np.float64]:
    """Single-test p-values of per-period Sharpe ratios via ``t = SR * sqrt(T)``.

    With ``standard_errors`` (one per Sharpe ratio, or a scalar) the statistic
    is ``t = SR / se`` instead, e.g. with
    :func:`backtest_audit.hac.sharpe_hac_standard_error` for autocorrelated
    returns. ``1 / sqrt(T)`` is the standard error under i.i.d. returns and a
    zero Sharpe ratio, as in Harvey & Liu.
    """
    sr = np.atleast_1d(np.asarray(sharpes, dtype=np.float64))
    t = sr / _standard_errors(sr, n_obs, standard_errors)
    return 2.0 * norm.sf(np.abs(t)) if two_sided else norm.sf(t)


def adjust_pvalues(
    pvalues: ArrayLike, method: HaircutMethod = "bhy", *, n_tests: int | None = None
) -> NDArray[np.float64]:
    """Adjust p-values for multiple testing.

    Parameters
    ----------
    pvalues:
        Raw p-values of the tests whose results you have.
    method:
        One of ``"bonferroni"``, ``"sidak"``, ``"holm"``, ``"bh"``, ``"bhy"``.
    n_tests:
        Total number of tests ``M`` that were run, if larger than the number
        of p-values supplied. Missing tests are treated as having p-value 1
        (no evidence), which leaves the Bonferroni / Sidak multipliers at
        ``M`` and never makes the step-wise methods less strict than with
        the missing tests omitted.

    Returns
    -------
    numpy.ndarray
        Adjusted p-values in the original order, capped at 1.
    """
    p = np.atleast_1d(np.asarray(pvalues, dtype=np.float64))
    if p.ndim != 1 or p.size == 0:
        raise ValueError("pvalues must be a non-empty 1-D array")
    if np.any((p < 0) | (p > 1)) or not np.all(np.isfinite(p)):
        raise ValueError("p-values must lie in [0, 1]")
    if method not in _METHODS:
        raise ValueError(f"unknown method {method!r}; choose from {_METHODS}")
    k = p.size
    m = k if n_tests is None else int(n_tests)
    if m < k:
        raise ValueError(f"n_tests ({m}) cannot be smaller than the number of p-values ({k})")

    if method == "bonferroni":
        return np.minimum(p * m, 1.0)
    if method == "sidak":
        return 1.0 - (1.0 - p) ** m

    full = np.concatenate([p, np.ones(m - k)])
    order = np.argsort(full, kind="stable")
    ranked = full[order]
    j = np.arange(1, m + 1)
    if method == "holm":
        adj_sorted = np.maximum.accumulate(np.minimum((m - j + 1) * ranked, 1.0))
    else:
        c = np.sum(1.0 / j) if method == "bhy" else 1.0
        scaled = np.minimum(m * c * ranked / j, 1.0)
        adj_sorted = np.minimum.accumulate(scaled[::-1])[::-1]
    adjusted = np.empty(m)
    adjusted[order] = adj_sorted
    return adjusted[:k]


@dataclass(frozen=True)
class HaircutResult:
    """Haircut Sharpe ratios for a set of tested strategies.

    Attributes
    ----------
    sharpe:
        Original per-period Sharpe ratios.
    haircut_sharpe:
        Sharpe ratios implied by the adjusted p-values, shrunk toward zero.
    p_value, adjusted_p_value:
        Single-test and multiple-testing-adjusted p-values.
    method:
        Adjustment used.
    n_tests:
        Number of tests ``M`` accounted for.
    """

    sharpe: NDArray[np.float64]
    haircut_sharpe: NDArray[np.float64]
    p_value: NDArray[np.float64]
    adjusted_p_value: NDArray[np.float64]
    method: str
    n_tests: int

    @property
    def haircut(self) -> NDArray[np.float64]:
        """Fractional haircut ``1 - HSR / SR`` (NaN where ``SR == 0``)."""
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(self.sharpe != 0, 1.0 - self.haircut_sharpe / self.sharpe, np.nan)


def haircut_sharpe_ratios(
    sharpes: ArrayLike,
    n_obs: int,
    *,
    method: HaircutMethod = "bhy",
    n_tests: int | None = None,
    two_sided: bool = True,
    standard_errors: ArrayLike | None = None,
) -> HaircutResult:
    """Haircut Sharpe ratios for multiple testing (Harvey & Liu 2015).

    Parameters
    ----------
    sharpes:
        Per-period Sharpe ratios of the strategies tested (one value is fine
        when combined with ``n_tests`` and a family-wise method).
    n_obs:
        Number of return observations ``T`` behind each Sharpe ratio.
    method:
        p-value adjustment, see :func:`adjust_pvalues`. ``"bhy"`` is the
        default, as recommended by Harvey & Liu.
    n_tests:
        Total number of strategies tested if more than ``len(sharpes)``.
    two_sided:
        Use two-sided p-values (default, as in Harvey & Liu) or one-sided
        p-values for ``SR > 0``.
    standard_errors:
        Standard error of each Sharpe ratio (or one for all), replacing
        ``1 / sqrt(T)`` both in the t-statistic and when mapping the adjusted
        p-value back to a Sharpe ratio, as in :func:`sharpe_pvalues`.

    Returns
    -------
    HaircutResult
        Haircut Sharpe ratios keep the sign of the original and are never
        further from zero than it.
    """
    sr = np.atleast_1d(np.asarray(sharpes, dtype=np.float64))
    se = _standard_errors(sr, n_obs, standard_errors)
    p = sharpe_pvalues(sr, n_obs, two_sided=two_sided, standard_errors=se)
    p_adj = adjust_pvalues(p, method, n_tests=n_tests)
    if two_sided:
        t_adj = norm.isf(p_adj / 2.0)
        hsr = np.sign(sr) * t_adj * se
    else:
        t_adj = np.maximum(norm.isf(p_adj), 0.0)
        hsr = t_adj * se
    # Adjusted p-values are never below the raw ones, so the haircut Sharpe
    # ratio cannot exceed the original in magnitude; clip float round-off.
    hsr = np.where(np.abs(hsr) > np.abs(sr), sr, hsr)
    return HaircutResult(
        sharpe=sr,
        haircut_sharpe=hsr,
        p_value=p,
        adjusted_p_value=p_adj,
        method=method,
        n_tests=sr.size if n_tests is None else int(n_tests),
    )
