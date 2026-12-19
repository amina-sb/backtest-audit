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
* ``"maxt"`` - family-wise error rate for correlated tests: the single-step
  max-T adjustment (Westfall & Young 1993), ``P(max_j |Z_j| >= |t_i|)`` with
  ``Z ~ N(0, C)`` and ``C`` the correlation matrix of the strategies' returns,
  simulated by :func:`maxt_adjusted_pvalues`
* ``"maxt_stepdown"`` - the step-down version of ``"maxt"`` (Westfall & Young
  1993, algorithm 2.8): same family-wise guarantee and the same adjustment for
  the best strategy, smaller adjusted p-values for the others

References
----------
Harvey, C. R. and Liu, Y. (2015). "Backtesting." Journal of Portfolio
Management 42(1).

Benjamini, Y. and Yekutieli, D. (2001). "The Control of the False Discovery
Rate in Multiple Testing under Dependency." Annals of Statistics 29(4).

Westfall, P. H. and Young, S. S. (1993). *Resampling-Based Multiple Testing.*
Wiley.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.stats import norm

from backtest_audit.trials import correlation_factor

__all__ = [
    "HaircutMethod",
    "HaircutResult",
    "adjust_pvalues",
    "haircut_sharpe_ratios",
    "maxt_adjusted_pvalues",
    "sharpe_pvalues",
]

HaircutMethod = Literal["bonferroni", "sidak", "holm", "bh", "bhy", "maxt", "maxt_stepdown"]
_METHODS = ("bonferroni", "sidak", "holm", "bh", "bhy")
_CORRELATED_METHODS = ("maxt", "maxt_stepdown")

# Tail probabilities whose plain Monte Carlo estimate is below this are
# re-estimated with the importance sampler, which has the smaller error there
# for independent and for strongly correlated tests (docs/design.md, section 4).
_IMPORTANCE_BELOW = 0.25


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
    if method in _CORRELATED_METHODS:
        raise ValueError(
            f"{method!r} needs the test statistics and their correlation; "
            "use maxt_adjusted_pvalues or haircut_sharpe_ratios(..., correlation=...)"
        )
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


def _validated_correlation(corr: ArrayLike, n: int) -> NDArray[np.float64]:
    c = np.asarray(corr, dtype=np.float64)
    if c.shape != (n, n):
        raise ValueError(f"correlation must be ({n}, {n}), got {c.shape}")
    if not np.all(np.isfinite(c)):
        raise ValueError("correlation contains NaN or infinite values")
    if not np.allclose(c, c.T, rtol=0.0, atol=1e-12):
        raise ValueError("correlation must be symmetric")
    if not np.allclose(np.diag(c), 1.0, rtol=0.0, atol=1e-12):
        raise ValueError("correlation must have a unit diagonal")
    if np.linalg.eigvalsh(c)[0] < -1e-8 * n:
        raise ValueError("correlation is not positive semi-definite")
    return c


def _tail_by_importance(
    c: float,
    subset: NDArray[np.intp],
    w: NDArray[np.float64],
    cov: NDArray[np.float64],
    rng: np.random.Generator,
    *,
    two_sided: bool,
) -> float:
    """Importance-sampling estimate of ``P(max_{j in subset} |Z_j| >= c)``.

    ``w`` holds ``(D, N)`` draws from ``N(0, cov)``; only the columns in
    ``subset`` enter the maximum (docs/design.md, section 4).
    """
    p_c = 2.0 * norm.sf(c) if two_sided else norm.sf(c)
    if p_c == 0.0:
        return 0.0
    n_draws = w.shape[0]
    # Draw Z | Z_i in the tail for i chosen uniformly from the subset: Z_i from
    # the truncated normal, the rest from N(0, C) conditioned on Z_i.
    i = subset[rng.integers(subset.size, size=n_draws)]
    u = rng.uniform(size=n_draws)
    if two_sided:
        zi = norm.isf(0.5 * u * p_c) * rng.choice((-1.0, 1.0), size=n_draws)
    else:
        zi = norm.isf(u * p_c)
    rows = np.arange(n_draws)
    cond = w[:, subset] + cov[i[:, None], subset] * (zi - w[rows, i])[:, None]
    exceed = np.abs(cond) >= c if two_sided else cond >= c
    count = np.maximum(exceed.sum(axis=1), 1)
    return float(subset.size * p_c * np.mean(1.0 / count))


def maxt_adjusted_pvalues(
    statistics: ArrayLike,
    correlation: ArrayLike,
    *,
    two_sided: bool = True,
    step_down: bool = False,
    n_draws: int = 10_000,
    seed: int | None = 0,
) -> NDArray[np.float64]:
    """Max-T adjusted p-values for jointly normal test statistics.

    Single-step (default): the adjusted p-value of statistic ``t_i`` is the
    probability that the largest of ``N`` null statistics reaches it,
    ``P(max_j |Z_j| >= |t_i|)`` with ``Z ~ N(0, C)`` (``max_j Z_j >= t_i``
    one-sided). It controls the family-wise error rate like Bonferroni and
    Sidak but uses the correlation between the tests: copies of one test need
    no adjustment, independent tests get Sidak's.

    Step-down (``step_down=True``, Westfall & Young 1993, algorithm 2.8): with
    the tests ranked by decreasing ``|t|``, the test ranked ``r`` is compared
    with the maximum over itself and the tests ranked below it only, and the
    adjusted p-values are made non-decreasing in rank. The largest statistic
    gets the single-step value; the others get smaller ones, so more of them
    are rejected at the same family-wise error rate. Independent tests get
    Holm's step-down Sidak.

    Each tail probability is estimated from simulated null statistics. Below
    0.25, an importance sampler takes over that draws from the mixture of the
    conditional laws
    ``Z | |Z_i| >= c``; its estimate ``N p / #{j : |Z_j| >= c}`` always lies in
    ``[p, N p]`` (docs/design.md, section 4). Results are clipped to the exact
    bounds: the raw p-value below, Sidak (two-sided, valid for any correlation)
    or Bonferroni (one-sided) above, each over the tests in the maximum.

    Parameters
    ----------
    statistics:
        Test statistics ``t_i``, asymptotically standard normal under the null,
        e.g. ``SR_i / se_i``.
    correlation:
        ``(N, N)`` correlation matrix of the statistics under the null; for
        Sharpe ratios, that of the strategies' returns.
    two_sided:
        Two-sided (default) or one-sided (large positive statistics) tests.
    step_down:
        Use the step-down adjustment instead of the single-step one.
    n_draws:
        Simulated null vectors for the plain estimate and again for each
        threshold that needs the importance sampler. The cost is
        ``O(n_draws * N^2)`` plus ``O(n_draws * N)`` per such threshold; the
        step-down adjustment can need one per test.
    seed:
        Seed for the simulation; ``None`` draws fresh entropy.

    Returns
    -------
    numpy.ndarray
        Adjusted p-values in the order of ``statistics``.
    """
    t = np.atleast_1d(np.asarray(statistics, dtype=np.float64))
    if t.ndim != 1 or t.size == 0:
        raise ValueError("statistics must be a non-empty 1-D array")
    if not np.all(np.isfinite(t)):
        raise ValueError("statistics contains NaN or infinite values")
    if n_draws < 2:
        raise ValueError(f"n_draws must be at least 2, got {n_draws}")
    n = t.size
    factor = correlation_factor(_validated_correlation(correlation, n))

    p = 2.0 * norm.sf(np.abs(t)) if two_sided else norm.sf(t)
    if n == 1:
        return p

    plain_rng, tail_rng = np.random.default_rng(seed).spawn(2)

    def draw(rng: np.random.Generator) -> NDArray[np.float64]:
        z: NDArray[np.float64] = rng.standard_normal((n_draws, factor.shape[1])) @ factor.T
        return z

    z = draw(plain_rng)
    if two_sided:
        z = np.abs(z)
    stat = np.abs(t) if two_sided else t

    if step_down:
        return _step_down_maxt(stat, p, z, draw, tail_rng, factor, two_sided=two_sided)

    maxima = np.sort(z.max(axis=1))
    thresholds, inverse = np.unique(stat, return_inverse=True)
    hits = n_draws - np.searchsorted(maxima, thresholds, side="left")
    estimate = hits / n_draws

    rare = np.flatnonzero(estimate < _IMPORTANCE_BELOW)
    if rare.size:
        w = draw(tail_rng)
        cov = factor @ factor.T  # covariance of the simulated vectors
        everyone = np.arange(n)
        for k in rare:
            estimate[k] = _tail_by_importance(
                thresholds[k], everyone, w, cov, tail_rng, two_sided=two_sided
            )

    return np.clip(estimate[inverse], p, _family_bound(p, n, two_sided=two_sided))


def _family_bound(
    p: NDArray[np.float64], size: int | NDArray[np.intp], *, two_sided: bool
) -> NDArray[np.float64]:
    """Exact upper bound on the max-T p-value over ``size`` tests."""
    if two_sided:
        with np.errstate(divide="ignore"):  # p = 1 gives log(0) and the right bound, 1
            bound: NDArray[np.float64] = -np.expm1(size * np.log1p(-p))  # Sidak
        return bound
    return np.minimum(size * p, 1.0)  # Bonferroni


def _step_down_maxt(
    stat: NDArray[np.float64],
    p: NDArray[np.float64],
    z: NDArray[np.float64],
    draw: Callable[[np.random.Generator], NDArray[np.float64]],
    tail_rng: np.random.Generator,
    factor: NDArray[np.float64],
    *,
    two_sided: bool,
) -> NDArray[np.float64]:
    n = stat.size
    order = np.argsort(-stat, kind="stable")
    # Column r: the largest null statistic among the tests ranked r and below.
    trailing = np.maximum.accumulate(z[:, order[::-1]], axis=1)[:, ::-1]
    estimate = np.mean(trailing >= stat[order], axis=0)
    del trailing
    p_ranked = p[order]
    upper = _family_bound(p_ranked, n - np.arange(n), two_sided=two_sided)

    w: NDArray[np.float64] | None = None
    cov = factor @ factor.T
    adjusted = np.empty(n)
    running = 0.0
    for r in range(n):
        # Once the running maximum reaches this test's upper bound, its own
        # estimate cannot change the result.
        if upper[r] > running:
            est = float(estimate[r])
            if est < _IMPORTANCE_BELOW:
                if w is None:
                    w = draw(tail_rng)
                est = _tail_by_importance(
                    float(stat[order[r]]), order[r:], w, cov, tail_rng, two_sided=two_sided
                )
            running = max(running, min(max(est, float(p_ranked[r])), float(upper[r])))
        adjusted[r] = running
    out = np.empty(n)
    out[order] = adjusted
    return out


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
    correlation: ArrayLike | None = None,
    seed: int | None = 0,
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
        default, as recommended by Harvey & Liu. ``"maxt"`` and
        ``"maxt_stepdown"`` use :func:`maxt_adjusted_pvalues` (single-step and
        step-down) and need ``correlation``.
    n_tests:
        Total number of strategies tested if more than ``len(sharpes)``.
    two_sided:
        Use two-sided p-values (default, as in Harvey & Liu) or one-sided
        p-values for ``SR > 0``.
    standard_errors:
        Standard error of each Sharpe ratio (or one for all), replacing
        ``1 / sqrt(T)`` both in the t-statistic and when mapping the adjusted
        p-value back to a Sharpe ratio, as in :func:`sharpe_pvalues`.
    correlation:
        ``(N, N)`` correlation matrix of the strategies' returns, for
        the max-T methods (``np.corrcoef(returns, rowvar=False)``). Every
        tested strategy must be included, so ``n_tests`` cannot exceed ``N``.
    seed:
        Seed for the max-T simulation.

    Returns
    -------
    HaircutResult
        Haircut Sharpe ratios keep the sign of the original and are never
        further from zero than it.
    """
    sr = np.atleast_1d(np.asarray(sharpes, dtype=np.float64))
    se = _standard_errors(sr, n_obs, standard_errors)
    p = sharpe_pvalues(sr, n_obs, two_sided=two_sided, standard_errors=se)
    if method in _CORRELATED_METHODS:
        if correlation is None:
            raise ValueError(f"method {method!r} needs the correlation of the strategies")
        if n_tests is not None and int(n_tests) != sr.size:
            raise ValueError(
                f"method {method!r} needs every tested strategy; got {sr.size} Sharpe "
                f"ratios and n_tests={n_tests}"
            )
        p_adj = maxt_adjusted_pvalues(
            sr / se,
            correlation,
            two_sided=two_sided,
            step_down=method == "maxt_stepdown",
            seed=seed,
        )
    else:
        if correlation is not None:
            raise ValueError(f"correlation is only used by {_CORRELATED_METHODS}")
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
