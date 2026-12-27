"""Probability of backtest overfitting (PBO) via combinatorially symmetric
cross-validation (CSCV).

Procedure (Bailey, Borwein, Lopez de Prado & Zhu, 2017):

1. Stack the returns of all ``N`` strategy configurations that were tried into
   a ``(T, N)`` matrix and cut its rows into ``S`` contiguous blocks.
2. For every way of choosing ``S/2`` blocks as the in-sample (IS) set - the
   remaining blocks form the out-of-sample (OOS) set - pick the configuration
   with the best IS performance and record its relative rank ``w`` among all
   configurations OOS, mapped to the logit ``lambda = log(w / (1 - w))``.
3. PBO is the fraction of splits with ``lambda <= 0``: how often the IS winner
   lands in the bottom half OOS.

A PBO near 0 means the selection procedure picks configurations that keep
working; a PBO around 0.5 or above means selecting the best backtest is no
better than (or worse than) picking at random.

Reference
---------
Bailey, D. H., Borwein, J., Lopez de Prado, M. and Zhu, Q. J. (2017).
"The Probability of Backtest Overfitting." Journal of Computational Finance
20(4).
"""

from __future__ import annotations

import itertools
import math
import os
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

try:
    from backtest_audit import _cscv
except ImportError:  # installed with BACKTEST_AUDIT_BUILD_PYTHON=OFF
    _cscv = None  # type: ignore[assignment]

__all__ = ["PBOResult", "probability_of_backtest_overfitting"]

Metric = Callable[[NDArray[np.float64]], NDArray[np.float64]]
Backend = Literal["auto", "cpp", "numpy"]

_CHUNK = 1024


@dataclass(frozen=True)
class PBOResult:
    """Outcome of a CSCV run.

    Attributes
    ----------
    pbo:
        Probability of backtest overfitting: share of splits whose IS-optimal
        configuration ranks at or below the OOS median.
    logits:
        ``lambda`` for each split, shape ``(n_combinations,)``.
    is_performance:
        IS performance of the selected configuration in each split.
    oos_performance:
        OOS performance of the same configuration in each split.
    selected:
        Column index of the IS-optimal configuration in each split.
    prob_oos_loss:
        Share of splits in which the selected configuration has negative OOS
        performance.
    degradation_slope, degradation_intercept:
        Least-squares fit ``oos = intercept + slope * is`` over the splits. A
        slope well below 1 (often negative) means IS performance overstates
        what carries over OOS.
    n_splits:
        Number of row blocks ``S``.
    n_trials:
        Number of configurations ``N``.
    backend:
        ``"cpp"`` if the compiled kernel evaluated the splits, else ``"numpy"``.
    """

    pbo: float
    logits: NDArray[np.float64]
    is_performance: NDArray[np.float64]
    oos_performance: NDArray[np.float64]
    selected: NDArray[np.int64]
    prob_oos_loss: float
    degradation_slope: float
    degradation_intercept: float
    n_splits: int
    n_trials: int
    backend: str = "numpy"

    @property
    def n_combinations(self) -> int:
        """Number of IS/OOS splits evaluated, ``C(S, S/2)``."""
        return int(self.logits.size)

    @property
    def selection_frequency(self) -> NDArray[np.float64]:
        """Share of splits in which each configuration was the IS winner."""
        counts = np.bincount(self.selected, minlength=self.n_trials)
        return counts / counts.sum()


def _use_compiled(backend: str, metric: Metric | None) -> bool:
    if backend == "numpy":
        return False
    if backend == "auto":
        return metric is None and _cscv is not None
    if backend != "cpp":
        raise ValueError(f"backend must be 'auto', 'cpp' or 'numpy', got {backend!r}")
    if metric is not None:
        raise ValueError("the compiled backend supports only the default Sharpe-ratio metric")
    if _cscv is None:
        raise RuntimeError(
            "backtest_audit was built without the compiled core; reinstall with a C++20 "
            "compiler or use backend='numpy'"
        )
    return True


def _available_cpus() -> int:
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:  # sched_getaffinity is Linux-only
        return os.cpu_count() or 1


def _resolve_jobs(n_jobs: int) -> int:
    if isinstance(n_jobs, bool) or not isinstance(n_jobs, (int, np.integer)):
        raise ValueError(f"n_jobs must be a positive integer or -1, got {n_jobs!r}")
    if n_jobs == -1:
        return _available_cpus()
    if n_jobs < 1:
        raise ValueError(f"n_jobs must be a positive integer or -1, got {n_jobs!r}")
    return int(n_jobs)


def _validate(trial_returns: ArrayLike, n_splits: int) -> NDArray[np.float64]:
    m = np.asarray(trial_returns, dtype=np.float64)
    if m.ndim != 2:
        raise ValueError(f"trial_returns must be 2-D (T, N), got shape {m.shape}")
    t, n = m.shape
    if n < 2:
        raise ValueError("need at least 2 strategy configurations (columns)")
    if not np.all(np.isfinite(m)):
        raise ValueError("trial_returns contains NaN or infinite values")
    if n_splits < 2 or n_splits % 2:
        raise ValueError(f"n_splits must be an even integer >= 2, got {n_splits}")
    if t < 2 * n_splits:
        raise ValueError(
            f"need at least 2 observations per block: T={t} is too short for n_splits={n_splits}"
        )
    return m


def _sharpe_from_sums(
    n: NDArray[np.float64], s1: NDArray[np.float64], s2: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Sharpe ratio (ddof=1) from counts, sums and sums of squares."""
    mean = s1 / n
    var = (s2 - n * mean**2) / (n - 1)
    var = np.where(var < 0, 0.0, var)  # guard tiny negative round-off
    with np.errstate(divide="ignore", invalid="ignore"):
        sr = mean / np.sqrt(var)
    if np.any(~np.isfinite(sr)):
        raise ValueError(_ZERO_VARIANCE)
    return sr


_ZERO_VARIANCE = (
    "a configuration has zero variance inside an IS/OOS split; "
    "Sharpe ratio is undefined - drop constant columns or use fewer splits"
)


@dataclass(frozen=True)
class _BlockStats:
    """Row count, column sums, sums of squares, minima and maxima of each row block."""

    count: NDArray[np.float64]  # (S,)
    sum: NDArray[np.float64]  # (S, N)
    sum_sq: NDArray[np.float64]  # (S, N)
    min: NDArray[np.float64]  # (S, N)
    max: NDArray[np.float64]  # (S, N)


def _block_stats(m: NDArray[np.float64], blocks: list[NDArray[np.int64]]) -> _BlockStats:
    return _BlockStats(
        count=np.array([b.size for b in blocks], dtype=np.float64),
        sum=np.stack([m[b].sum(axis=0) for b in blocks]),
        sum_sq=np.stack([(m[b] ** 2).sum(axis=0) for b in blocks]),
        min=np.stack([m[b].min(axis=0) for b in blocks]),
        max=np.stack([m[b].max(axis=0) for b in blocks]),
    )


def _active_blocks(stats: _BlockStats) -> NDArray[np.float64] | None:
    """Blocks outside each trial's largest group of blocks constant at one value.

    A half made only of blocks that are constant at the same value has zero
    variance, but its sums leave a variance of round-off, either sign, so the
    Sharpe ratio can come out finite. Such a half needs ``S / 2`` blocks of
    the group, so only a group that large is marked (0 in the result); a half
    is constant exactly when it has no active block, or holds every active
    block of the trial. ``None`` if no trial has such a group.
    """
    n_blocks = stats.count.size
    constant = stats.min == stats.max
    candidates = np.flatnonzero(constant.sum(axis=0) >= n_blocks // 2)
    if candidates.size == 0:
        return None
    active = np.ones(constant.shape)
    for j in candidates:
        values, counts = np.unique(stats.min[constant[:, j], j], return_counts=True)
        largest = int(np.argmax(counts))
        if counts[largest] >= n_blocks // 2:
            active[:, j] = ~(constant[:, j] & (stats.min[:, j] == values[largest]))
    return active if np.any(active == 0.0) else None


def _split_performance_sharpe(
    stats: _BlockStats, combos: NDArray[np.int64], active: NDArray[np.float64] | None = None
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Vectorised IS/OOS Sharpe ratios for a chunk of combinations."""
    counts, s1, s2 = stats.count, stats.sum, stats.sum_sq
    indicator = np.zeros((combos.shape[0], counts.size))
    np.put_along_axis(indicator, combos, 1.0, axis=1)
    if active is not None:
        is_active = indicator @ active  # small integers: exact
        if np.any((is_active == 0.0) | (is_active == active.sum(axis=0))):
            raise ValueError(_ZERO_VARIANCE)
    n_is = (indicator @ counts)[:, None]
    s1_is, s2_is = indicator @ s1, indicator @ s2
    n_oos = counts.sum() - n_is
    s1_oos, s2_oos = s1.sum(axis=0) - s1_is, s2.sum(axis=0) - s2_is
    return (
        _sharpe_from_sums(n_is, s1_is, s2_is),
        _sharpe_from_sums(n_oos, s1_oos, s2_oos),
    )


def _select_best(perf: NDArray[np.float64], tol: float) -> NDArray[np.int64]:
    """Column of the first value within ``tol`` of each row's maximum.

    With ``tol = 0`` this is ``numpy.argmax``.
    """
    if tol == 0.0:
        return np.argmax(perf, axis=1)
    threshold = perf.max(axis=1, keepdims=True) - tol
    return np.argmax(perf >= threshold, axis=1)


def _rank_of_selected(
    perf: NDArray[np.float64], best: NDArray[np.int64], tol: float = 0.0
) -> NDArray[np.float64]:
    """Average rank (1 = lowest) of ``perf[i, best[i]]`` within row ``i``.

    Values within ``tol`` of the selected one count as tied with it. With
    ``tol = 0`` this equals ``rankdata(perf, method="average", axis=1)[rows, best]``,
    but it counts smaller and tied values instead of sorting every row: ``O(N)``
    per row.
    """
    value = np.take_along_axis(perf, best[:, None], axis=1)
    lo, hi = value - tol, value + tol
    below = np.count_nonzero(perf < lo, axis=1)
    tied = np.count_nonzero((perf >= lo) & (perf <= hi), axis=1)
    return below + (tied + 1) / 2.0


def _split_performance_custom(
    m: NDArray[np.float64],
    blocks: list[NDArray[np.int64]],
    combos: NDArray[np.int64],
    metric: Metric,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    n_blocks = len(blocks)
    is_perf = np.empty((combos.shape[0], m.shape[1]))
    oos_perf = np.empty_like(is_perf)
    for i, combo in enumerate(combos):
        chosen = set(combo.tolist())
        is_rows = np.concatenate([blocks[j] for j in combo])
        oos_rows = np.concatenate([blocks[j] for j in range(n_blocks) if j not in chosen])
        is_perf[i] = np.asarray(metric(m[is_rows]), dtype=np.float64)
        oos_perf[i] = np.asarray(metric(m[oos_rows]), dtype=np.float64)
    if not (np.all(np.isfinite(is_perf)) and np.all(np.isfinite(oos_perf))):
        raise ValueError("metric returned NaN or infinite values")
    return is_perf, oos_perf


def _cscv_numpy(
    m: NDArray[np.float64],
    blocks: list[NDArray[np.int64]],
    metric: Metric | None,
    tol: float,
    logits: NDArray[np.float64],
    is_sel: NDArray[np.float64],
    oos_sel: NDArray[np.float64],
    selected: NDArray[np.int64],
) -> None:
    """Fill the per-split outputs, 1,024 splits at a time."""
    n_trials = m.shape[1]
    all_combos = itertools.combinations(range(len(blocks)), len(blocks) // 2)
    stats = _block_stats(m, blocks) if metric is None else None
    active = _active_blocks(stats) if stats is not None else None
    start = 0
    while start < logits.size:
        chunk = np.array(list(itertools.islice(all_combos, _CHUNK)), dtype=np.int64)
        if metric is None:
            assert stats is not None
            is_perf, oos_perf = _split_performance_sharpe(stats, chunk, active)
        else:
            is_perf, oos_perf = _split_performance_custom(m, blocks, chunk, metric)
        best = _select_best(is_perf, tol)
        rows = np.arange(chunk.shape[0])
        oos_rank = _rank_of_selected(oos_perf, best, tol)
        omega = oos_rank / (n_trials + 1.0)
        stop = start + chunk.shape[0]
        logits[start:stop] = np.log(omega / (1.0 - omega))
        is_sel[start:stop] = is_perf[rows, best]
        oos_sel[start:stop] = oos_perf[rows, best]
        selected[start:stop] = best
        start = stop


def probability_of_backtest_overfitting(
    trial_returns: ArrayLike,
    *,
    n_splits: int = 16,
    metric: Metric | None = None,
    backend: Backend = "auto",
    tie_tolerance: float = 1e-9,
    n_jobs: int = 1,
) -> PBOResult:
    """Estimate the probability of backtest overfitting with CSCV.

    Parameters
    ----------
    trial_returns:
        2-D array of shape ``(T, N)``: periodic returns of every strategy
        configuration tried, aligned in time (a pandas DataFrame works).
    n_splits:
        Number ``S`` of contiguous row blocks; must be even. The number of
        splits evaluated is ``C(S, S/2)`` (12,870 for the default 16). Rows
        are divided as evenly as possible (``numpy.array_split``).
    metric:
        Performance measure used both to select IS and to rank OOS. Receives
        a ``(t, N)`` array of returns and must return ``N`` scores where
        higher is better. Defaults to the per-period Sharpe ratio, which uses
        a fast path computed from per-block sums.
    backend:
        Where the Sharpe-ratio splits are evaluated: ``"cpp"`` (the compiled
        kernel), ``"numpy"``, or ``"auto"`` (compiled if it was built, else
        NumPy). Both give the same results up to floating-point round-off,
        which ``tie_tolerance`` keeps from deciding selections. A custom
        ``metric`` always runs in Python.
    tie_tolerance:
        Performance values that differ by at most this much (absolute, in
        the units of ``metric``; per-period Sharpe ratio by default) are
        treated as equal: the IS winner is the first configuration within
        the tolerance of the best, and OOS values within the tolerance of
        the winner's share its rank. The default is far above floating-point
        round-off of the Sharpe ratio and far below its sampling error; it
        makes copies of a configuration at different leverage tie, as they
        should. ``0`` compares values exactly.
    n_jobs:
        Threads used by the compiled backend: a positive count, or ``-1`` for
        every CPU this process may run on. The results do not depend on it,
        bit for bit. The NumPy backend always runs on one thread.

    Returns
    -------
    PBOResult
    """
    m = _validate(trial_returns, n_splits)
    if not (math.isfinite(tie_tolerance) and tie_tolerance >= 0.0):
        raise ValueError(f"tie_tolerance must be finite and >= 0, got {tie_tolerance}")
    n_threads = _resolve_jobs(n_jobs)
    use_cpp = _use_compiled(backend, metric)
    n_trials = m.shape[1]
    blocks = [np.asarray(b) for b in np.array_split(np.arange(m.shape[0]), n_splits)]
    n_comb = math.comb(n_splits, n_splits // 2)

    logits = np.empty(n_comb)
    is_sel = np.empty(n_comb)
    oos_sel = np.empty(n_comb)
    selected = np.empty(n_comb, dtype=np.int64)

    if use_cpp:
        stats = _block_stats(m, blocks)
        _cscv.cscv_sharpe(
            stats.count,
            stats.sum,
            stats.sum_sq,
            stats.min,
            stats.max,
            logits,
            is_sel,
            oos_sel,
            selected,
            tie_tolerance,
            n_threads,
        )
    else:
        _cscv_numpy(m, blocks, metric, tie_tolerance, logits, is_sel, oos_sel, selected)

    slope, intercept = 0.0, float(oos_sel.mean())
    if np.ptp(is_sel) > 0:
        slope, intercept = (float(c) for c in np.polyfit(is_sel, oos_sel, 1))

    return PBOResult(
        pbo=float(np.mean(logits <= 0.0)),
        logits=logits,
        is_performance=is_sel,
        oos_performance=oos_sel,
        selected=selected,
        prob_oos_loss=float(np.mean(oos_sel < 0.0)),
        degradation_slope=slope,
        degradation_intercept=intercept,
        n_splits=n_splits,
        n_trials=n_trials,
        backend="cpp" if use_cpp else "numpy",
    )
