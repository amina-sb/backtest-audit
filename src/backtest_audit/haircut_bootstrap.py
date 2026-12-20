"""Bootstrap max-T haircuts (Romano & Wolf 2005).

The max-T adjustments in :mod:`backtest_audit.haircut` draw the null
statistics from ``N(0, C)`` with ``C`` the correlation of per-bar returns. Under
serial dependence the Sharpe ratios are correlated through the long-run
covariance instead, and fat-tailed returns give t-statistics with heavier tails
than the normal. Here the null distribution comes from the data: whole rows of
the ``(T, N)`` return matrix are resampled in circular blocks (Politis & Romano
1992), which keeps the cross-correlation, the short-range serial dependence and
the tails, and every resample yields ``N`` studentized statistics centred at the
observed Sharpe ratios, as in the interval of Ledoit & Wolf (2008).

References
----------
Romano, J. P. and Wolf, M. (2005). "Stepwise Multiple Testing as Formalized
Data Snooping." Econometrica 73(4).

Romano, J. P. and Wolf, M. (2016). "Efficient Computation of Adjusted p-Values
for Resampling-Based Stepdown Multiple Testing." Statistics & Probability
Letters 113.

Ledoit, O. and Wolf, M. (2008). "Robust Performance Hypothesis Testing with the
Sharpe Ratio." Journal of Empirical Finance 15(5).

Davison, A. C. and Hinkley, D. V. (1997). *Bootstrap Methods and their
Application.* Cambridge University Press.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from backtest_audit.bootstrap import optimal_block_length
from backtest_audit.hac import _sharpe_influence, sharpe_hac_standard_error
from backtest_audit.haircut import HaircutResult

__all__ = [
    "BootstrapHaircutMethod",
    "bootstrap_haircut_sharpe_ratios",
    "bootstrap_maxt_adjusted_pvalues",
]

BootstrapHaircutMethod = Literal["bootstrap_maxt", "bootstrap_maxt_stepdown"]

# Resamples are processed in chunks of about this many elements.
_CHUNK = 1 << 21


@dataclass(frozen=True)
class _NullDraws:
    """Observed and resampled statistics of every column."""

    sharpe: NDArray[np.float64]  # (N,)
    standard_error: NDArray[np.float64]  # (N,) HAC
    stat: NDArray[np.float64]  # (N,) |t| two-sided, t one-sided
    boot: NDArray[np.float64]  # (B, N) |t*| two-sided, t* one-sided
    block_length: int


def _validated_returns(returns: ArrayLike) -> NDArray[np.float64]:
    m = np.asarray(returns, dtype=np.float64)
    if m.ndim == 1:
        m = m[:, None]
    if m.ndim != 2 or m.shape[1] == 0:
        raise ValueError(f"returns must be 2-D (T, N), got shape {m.shape}")
    if m.shape[0] < 10:
        raise ValueError(f"returns needs at least 10 rows, got {m.shape[0]}")
    if not np.all(np.isfinite(m)):
        raise ValueError("returns contains NaN or infinite values; clean them first")
    flat = np.flatnonzero(np.ptp(m, axis=0) == 0.0)
    if flat.size:
        raise ValueError(f"columns {flat.tolist()} have zero variance")
    return m


def _block_length(m: NDArray[np.float64], block_length: int | None) -> int:
    t = m.shape[0]
    if block_length is None:
        # One length for all columns, since rows are resampled jointly: the
        # median of the per-column choices for the studentized interval.
        z = _sharpe_influence(m.T)
        lengths = [optimal_block_length(z[j], kind="circular") for j in range(m.shape[1])]
        return min(max(round(float(np.median(lengths))), 1), t // 2)
    if isinstance(block_length, bool) or not isinstance(block_length, (int, np.integer)):
        raise TypeError(f"block_length must be an integer, got {block_length!r}")
    # One block would make every resample a rotation of the data, whose
    # block-sum standard error is exactly zero.
    if not 1 <= block_length <= t // 2:
        raise ValueError(
            f"block_length must be in [1, {t // 2}] (at least two blocks), got {block_length}"
        )
    return int(block_length)


def _window_sums(x: NDArray[np.float64], b: int) -> NDArray[np.float64]:
    """Sums of ``b`` consecutive rows starting at each of the first ``len(x) - b + 1`` rows."""
    cs = np.concatenate([np.zeros((1, x.shape[1])), np.cumsum(x, axis=0)])
    result: NDArray[np.float64] = cs[b:] - cs[:-b]
    return result


def _null_draws(
    returns: ArrayLike,
    *,
    two_sided: bool,
    n_boot: int,
    block_length: int | None,
    seed: int | np.random.Generator | None,
) -> _NullDraws:
    m = _validated_returns(returns)
    if n_boot < 1:
        raise ValueError(f"n_boot must be positive, got {n_boot}")
    t_obs, n = m.shape
    b = _block_length(m, block_length)
    rng = np.random.default_rng(seed)

    sharpe = m.mean(axis=0) / m.std(axis=0, ddof=1)
    se = np.array([sharpe_hac_standard_error(m[:, j]) for j in range(n)])

    # Every statistic of a resample is a function of the sums of x and x^2
    # over its blocks, and a block is determined by its start, so the sums of
    # all T possible blocks are computed once. Columns are centred first so
    # that the variance is not a difference of two large numbers.
    mu = m.mean(axis=0)
    c = m - mu
    wrapped = np.concatenate([c, c[: b - 1]])
    s1 = _window_sums(wrapped, b)  # (T, N)
    s2 = _window_sums(wrapped * wrapped, b)
    floor = 1e-12 * (c * c).mean(axis=0)

    n_blocks = -(-t_obs // b)
    length = n_blocks * b
    chunk = max(1, _CHUNK // (n_blocks * n))
    boot = np.empty((n_boot, n))
    for start in range(0, n_boot, chunk):
        stop = min(start + chunk, n_boot)
        # Same draws as circular_block_bootstrap_indices.
        starts = rng.integers(0, t_obs, size=(stop - start, n_blocks))
        blk1, blk2 = s1[starts], s2[starts]  # (k, n_blocks, N)
        a = blk1.sum(axis=1) / length  # mean of the centred resample
        v = blk2.sum(axis=1) / length - a * a
        if not np.all(v > floor):
            raise ValueError(
                "a resample has zero variance; the series is too short or too flat "
                "for this block length"
            )
        m1 = mu + a
        sr = m1 / np.sqrt(v * length / (length - 1))
        # Block sums of the influence series of hac._sharpe_influence,
        # z_t = v^(-3/2) (m2 (x_t - m1) - m1 / 2 (x_t^2 - m2)), whose long-run
        # variance in the resample is the mean square of the scaled block sums
        # (Gotze & Kunsch 1996).
        m2 = (v + m1 * m1)[:, None, :]
        m1b, ab = m1[:, None, :], a[:, None, :]
        sq = b * mu * mu + 2.0 * mu * blk1 + blk2  # block sums of x^2
        zsum = m2 * (blk1 - b * ab) - 0.5 * m1b * (sq - b * m2)
        boot_se = np.sqrt((zsum * zsum).mean(axis=1) / b / length) / v**1.5
        boot[start:stop] = (sr - sharpe) / boot_se

    stat = sharpe / se
    if two_sided:
        stat, boot = np.abs(stat), np.abs(boot)
    return _NullDraws(sharpe=sharpe, standard_error=se, stat=stat, boot=boot, block_length=b)


def _max_hits(draws: _NullDraws, *, step_down: bool) -> NDArray[np.int64]:
    """Resamples whose maximum over the competing columns reaches each statistic.

    Single-step: the maximum over all columns. Step-down (Romano & Wolf 2016,
    algorithm 4.1): with the columns ranked by decreasing statistic, the
    maximum over the column and those ranked below it, followed by a running
    maximum over ranks so that the adjusted p-values are monotone.
    """
    stat, boot = draws.stat, draws.boot
    if not step_down:
        maxima = np.sort(boot.max(axis=1))
        hits: NDArray[np.int64] = maxima.size - np.searchsorted(maxima, stat, side="left")
        return hits
    order = np.argsort(-stat, kind="stable")
    trailing = np.maximum.accumulate(boot[:, order[::-1]], axis=1)[:, ::-1]
    ranked = np.maximum.accumulate(np.sum(trailing >= stat[order], axis=0))
    out = np.empty(stat.size, dtype=np.int64)
    out[order] = ranked
    return out


def _pvalues(hits: NDArray[np.int64], n_boot: int) -> NDArray[np.float64]:
    # (1 + hits) / (1 + B) counts the observed sample as one of the draws: a
    # valid p-value for any B, never 0 (Davison & Hinkley 1997, section 4.2.1).
    result: NDArray[np.float64] = (1.0 + hits) / (1.0 + n_boot)
    return result


def bootstrap_maxt_adjusted_pvalues(
    returns: ArrayLike,
    *,
    two_sided: bool = True,
    step_down: bool = False,
    n_boot: int = 2000,
    block_length: int | None = None,
    seed: int | np.random.Generator | None = 0,
) -> NDArray[np.float64]:
    """Bootstrap max-T adjusted p-values of the columns' Sharpe ratios.

    The statistic of column ``j`` is ``t_j = SR_j / se_j``, with ``se_j`` the
    HAC standard error (:func:`~backtest_audit.hac.sharpe_hac_standard_error`).
    Each of ``n_boot`` circular-block resamples of the rows gives
    ``t*_j = (SR*_j - SR_j) / se*_j``, centred at the observed Sharpe ratio so
    that it follows the null distribution, and studentized with the block-sum
    standard error of the resample (Ledoit & Wolf 2008). The single-step
    adjusted p-value is ``(1 + #{b : max_j |t*_bj| >= |t_i|}) / (1 + B)``.

    With ``step_down=True`` the tests are ranked by decreasing ``|t|`` and each
    is compared with the maximum over itself and the tests ranked below it,
    then the p-values are made non-decreasing in rank (Romano & Wolf 2005).
    The largest statistic keeps its single-step value; the others can only get
    smaller ones.

    Parameters
    ----------
    returns:
        ``(T, N)`` periodic excess returns, one column per configuration, at
        least 10 rows, without NaN or flat columns.
    two_sided:
        Two-sided (default) or one-sided (large positive Sharpe ratios) tests.
    step_down:
        Use the step-down adjustment instead of the single-step one.
    n_boot:
        Number of resamples ``B``; p-values are multiples of ``1 / (1 + B)``.
        The cost is ``O(B T N)``.
    block_length:
        Block length in bars, shared by all columns, at most ``T // 2`` so that
        every resample has at least two blocks. ``None`` takes the median
        over columns of :func:`~backtest_audit.bootstrap.optimal_block_length`
        (``kind="circular"``) on each Sharpe ratio's influence series.
    seed:
        Seed or generator for the resamples.

    Returns
    -------
    numpy.ndarray
        Adjusted p-values in the order of the columns.
    """
    draws = _null_draws(
        returns, two_sided=two_sided, n_boot=n_boot, block_length=block_length, seed=seed
    )
    return _pvalues(_max_hits(draws, step_down=step_down), n_boot)


def bootstrap_haircut_sharpe_ratios(
    returns: ArrayLike,
    *,
    step_down: bool = False,
    two_sided: bool = True,
    n_boot: int = 2000,
    block_length: int | None = None,
    seed: int | np.random.Generator | None = 0,
) -> HaircutResult:
    """Haircut Sharpe ratios with the bootstrap max-T adjustment.

    Same statistics and resamples as :func:`bootstrap_maxt_adjusted_pvalues`.
    The single-test p-value of column ``i`` is its bootstrap p-value,
    ``(1 + #{b : |t*_bi| >= |t_i|}) / (1 + B)``, and the haircut Sharpe ratio
    is ``sign(SR_i) c_i se_i``, where ``c_i`` is the largest threshold whose
    single-test bootstrap p-value is at least the adjusted one. Both use the
    same draws as the adjustment, so the adjusted p-value is never below the
    raw one and the haircut Sharpe ratio is never further from zero than the
    original.

    Parameters
    ----------
    returns:
        ``(T, N)`` periodic excess returns of every configuration tested.
    step_down:
        Step-down instead of single-step adjustment (method
        ``"bootstrap_maxt_stepdown"`` in the result).
    two_sided, n_boot, block_length, seed:
        See :func:`bootstrap_maxt_adjusted_pvalues`.

    Returns
    -------
    HaircutResult
        ``n_tests`` is ``N``. The bootstrap cannot account for configurations
        whose returns are not supplied.
    """
    draws = _null_draws(
        returns, two_sided=two_sided, n_boot=n_boot, block_length=block_length, seed=seed
    )
    hits = _max_hits(draws, step_down=step_down)
    # Largest threshold c with #{b : t*_bi >= c} >= hits_i: the hits_i-th
    # largest resampled statistic of the column, capped at the observed one.
    desc = -np.sort(-draws.boot, axis=0)
    cols = np.arange(draws.stat.size)
    c = np.where(hits > 0, desc[np.maximum(hits - 1, 0), cols], np.inf)
    c = np.minimum(c, draws.stat)
    if two_sided:
        hsr = np.sign(draws.sharpe) * c * draws.standard_error
    else:
        hsr = np.maximum(c, 0.0) * draws.standard_error
    own = np.sum(draws.boot >= draws.stat, axis=0)
    method = "bootstrap_maxt_stepdown" if step_down else "bootstrap_maxt"
    return HaircutResult(
        sharpe=draws.sharpe,
        haircut_sharpe=hsr,
        p_value=_pvalues(own, n_boot),
        adjusted_p_value=_pvalues(hits, n_boot),
        method=method,
        n_tests=int(draws.stat.size),
    )
