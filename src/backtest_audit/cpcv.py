"""Combinatorial purged cross-validation (CPCV).

A walk-forward backtest of a fitted model produces one out-of-sample path, so
its Sharpe ratio is a single draw. CPCV (Lopez de Prado 2018, ch. 12) cuts the
``T`` observations into ``N`` contiguous groups and uses every choice of ``k``
groups as the test set, training on the rest. That gives ``C(N, k)`` splits in
which every group is tested ``C(N - 1, k - 1)`` times.

Labels that look ahead (a 10-bar forward return, a triple-barrier outcome) leak
across a train/test boundary: a training row just before the test set shares
most of its label with the first test rows. Every row ``i`` therefore carries a
label span ``[i, e_i]``, the bars its label is computed from, and a training
row whose span overlaps the span of a test block is *purged* (dropped).
Features can leak the other way too: a moving average fitted on rows right
after a test block was computed from test-period prices. An *embargo* drops a
further ``embargo`` training rows after the end of each test block's label span.

The test predictions recombine into ``phi = C(N - 1, k - 1)`` full-length
backtest paths: path ``p`` takes each group from the ``p``-th split that tests
it. Their Sharpe ratios form a distribution rather than one number.

Reference
---------
Lopez de Prado, M. (2018). *Advances in Financial Machine Learning*. Wiley.
Chapters 7 (purging and embargo) and 12 (CPCV).
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from backtest_audit.stats import sharpe_ratio

__all__ = ["CPCVPaths", "CPCVSplit", "CombinatorialPurgedCV"]


@dataclass(frozen=True)
class CPCVSplit:
    """One train/test split.

    Attributes
    ----------
    train, test:
        Sorted row positions of the training and test observations.
    test_groups:
        Indices of the groups that form the test set, in increasing order.
    n_purged:
        Rows outside the test set dropped from training because their label
        span overlaps a test block's.
    n_embargoed:
        Further rows dropped by the embargo after a test block.
    """

    train: NDArray[np.int64]
    test: NDArray[np.int64]
    test_groups: tuple[int, ...]
    n_purged: int = 0
    n_embargoed: int = 0


@dataclass(frozen=True)
class CPCVPaths:
    """Out-of-sample backtest paths recombined from the CPCV test sets.

    Attributes
    ----------
    returns:
        Strategy returns of every path, shape ``(T, n_paths)``; column ``p``
        is a complete out-of-sample backtest of all ``T`` rows.
    sharpe:
        Per-period Sharpe ratio of each path.
    assignment:
        Split used for each group in each path, shape ``(n_paths, N)``;
        ``None`` for paths built with :meth:`from_returns`.
    """

    returns: NDArray[np.float64]
    sharpe: NDArray[np.float64]
    assignment: NDArray[np.int64] | None = None

    @classmethod
    def from_returns(cls, returns: ArrayLike) -> CPCVPaths:
        """Paths from a ``(T, n_paths)`` matrix of path returns computed elsewhere.

        For paths saved to a file, or recombined by another CPCV implementation.
        Every column must be a complete backtest of the same ``T`` rows.
        """
        arr = np.asarray(returns, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[:, None]
        if arr.ndim != 2 or arr.shape[1] == 0:
            raise ValueError(f"path returns must have shape (T, n_paths), got {arr.shape}")
        if arr.shape[0] < 3:
            raise ValueError(f"path returns need at least 3 rows, got {arr.shape[0]}")
        if not np.all(np.isfinite(arr)):
            raise ValueError("path returns contain NaN or infinite values")
        sharpe = np.array([sharpe_ratio(arr[:, p]) for p in range(arr.shape[1])])
        return cls(returns=arr, sharpe=sharpe)

    @property
    def n_paths(self) -> int:
        return int(self.sharpe.size)

    @property
    def mean_sharpe(self) -> float:
        return float(np.mean(self.sharpe))

    @property
    def mean_returns(self) -> NDArray[np.float64]:
        """Row-wise mean of the path returns, shape ``(T,)``.

        Row ``t`` averages the returns of the ``n_paths`` models that tested
        it, so this is the out-of-sample backtest of an equal-weight ensemble
        of the CPCV models. Its Sharpe ratio is not ``mean_sharpe``: averaging
        lowers the volatility wherever the models disagree.
        """
        return self.returns.mean(axis=1)

    @property
    def sharpe_std(self) -> float:
        """Standard deviation of the path Sharpe ratios (``ddof=1``; 0 for one path).

        The paths share training data, so this understates the sampling error
        of ``mean_sharpe``; read it as the spread across paths.
        """
        if self.n_paths < 2:
            return 0.0
        return float(np.std(self.sharpe, ddof=1))

    @property
    def prob_loss(self) -> float:
        """Share of paths with a negative Sharpe ratio."""
        return float(np.mean(self.sharpe < 0.0))

    def _assignment(self) -> NDArray[np.int64]:
        if self.assignment is None:
            raise ValueError(
                "split returns need paths from CombinatorialPurgedCV.paths; "
                "paths built with from_returns keep no split assignment"
            )
        return self.assignment

    def split_mean_returns(self) -> NDArray[np.float64]:
        """Mean test return of every split, in the order of the splits.

        Rebuilt from the paths: each split's test set on group ``g`` sits in
        exactly one path. Needs the split assignment, so paths built with
        :meth:`from_returns` raise ``ValueError``.
        """
        assignment = self._assignment()
        n_paths, n_groups = assignment.shape
        bounds = _group_bounds(self.returns.shape[0], n_groups)
        n_splits = int(assignment.max()) + 1
        sums = np.zeros(n_splits)
        counts = np.zeros(n_splits)
        for p in range(n_paths):
            for g in range(n_groups):
                s = assignment[p, g]
                sums[s] += self.returns[bounds[g] : bounds[g + 1], p].sum()
                counts[s] += bounds[g + 1] - bounds[g]
        return sums / counts

    def nadeau_bengio_factor(self) -> float:
        """Nadeau-Bengio standard error of the ensemble's mean return over the i.i.d. one.

        The corrected variance of a mean over ``J`` train/test splits is
        ``(1 / J + n_test / n_train) * s^2`` with ``s^2`` the sample variance of
        the ``J`` split means (Nadeau & Bengio 2003); ``n_test / n_train`` is
        ``k / (N - k)`` here. The i.i.d. error is ``sd(mean_returns) / sqrt(T)``.
        A factor above 1 says that the splits disagree more than the rows of
        the ensemble do, which is what shared training data causes. It is not
        floored: values below 1 are common when nothing is shared that
        matters. Paths built with :meth:`from_returns` raise ``ValueError``.
        """
        means = self.split_mean_returns()
        n_paths, n_groups = self._assignment().shape
        n_splits = means.size
        k = n_paths * n_groups // n_splits
        ensemble = self.mean_returns
        iid = float(np.std(ensemble, ddof=1)) / math.sqrt(ensemble.size)
        if iid == 0.0:
            return math.nan
        corrected = math.sqrt((1.0 / n_splits + k / (n_groups - k)) * float(np.var(means, ddof=1)))
        return corrected / iid

    def summary(self) -> str:
        return (
            f"{self.n_paths} CPCV paths: Sharpe ratio {self.mean_sharpe:.3f} "
            f"+/- {self.sharpe_std:.3f} (min {self.sharpe.min():.3f}, "
            f"max {self.sharpe.max():.3f}), {self.prob_loss:.0%} of paths lose money"
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_paths": self.n_paths,
            "sharpe": self.sharpe.tolist(),
            "mean_sharpe": self.mean_sharpe,
            "sharpe_std": self.sharpe_std,
            "prob_loss": self.prob_loss,
        }


def _group_bounds(n_obs: int, n_groups: int) -> NDArray[np.int64]:
    size, extra = divmod(n_obs, n_groups)
    lengths = np.full(n_groups, size, dtype=np.int64)
    lengths[:extra] += 1
    return np.concatenate(([0], np.cumsum(lengths)))


def _positive_int(value: object, name: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}, got {value}")
    return int(value)


def _label_end(label_end: ArrayLike | None, horizon: int, n_obs: int) -> NDArray[np.int64]:
    rows = np.arange(n_obs, dtype=np.int64)
    if label_end is None:
        return np.minimum(rows + horizon, n_obs - 1)
    raw = np.asarray(label_end)
    if raw.shape != (n_obs,):
        raise ValueError(f"label_end must have shape ({n_obs},), got {raw.shape}")
    if raw.dtype.kind not in "iu":
        if raw.dtype.kind != "f" or not np.all(np.isfinite(raw)) or np.any(raw != np.round(raw)):
            raise ValueError("label_end must hold integer row positions")
    end = raw.astype(np.int64)
    if np.any(end < rows):
        first = int(np.flatnonzero(end < rows)[0])
        raise ValueError(f"label_end[{first}] = {end[first]} is before its own row")
    if np.any(end >= n_obs):
        first = int(np.flatnonzero(end >= n_obs)[0])
        raise ValueError(
            f"label_end[{first}] = {end[first]} is past the last row ({n_obs - 1}); "
            "drop rows whose label is not observed"
        )
    return end


def _test_blocks(groups: tuple[int, ...], bounds: NDArray[np.int64]) -> list[tuple[int, int]]:
    """First and last row of each run of adjacent test groups."""
    blocks: list[tuple[int, int]] = []
    for g in groups:
        start, stop = int(bounds[g]), int(bounds[g + 1]) - 1
        if blocks and blocks[-1][1] == start - 1:
            blocks[-1] = (blocks[-1][0], stop)
        else:
            blocks.append((start, stop))
    return blocks


@dataclass(frozen=True)
class CombinatorialPurgedCV:
    """Combinatorial cross-validation over contiguous groups of observations.

    Parameters
    ----------
    n_groups:
        Number of contiguous groups ``N`` the observations are cut into. Group
        sizes differ by at most one; the first ``T mod N`` groups are longer.
    n_test_groups:
        Number of groups ``k`` in each test set, ``1 <= k < N``. ``k = 1`` is
        ordinary (unshuffled) k-fold cross-validation.
    horizon:
        Label horizon in rows: row ``i``'s label is computed from rows ``i`` to
        ``i + horizon`` (cut at the last row). 0 means labels do not overlap and
        nothing is purged. Overridden by ``label_end`` in :meth:`splits`.
    embargo:
        Training rows dropped after the end of each test block's label span.
        Lopez de Prado suggests about 1% of the rows; set it to the longest
        look-back of any feature that could carry test-period information.
    """

    n_groups: int = 6
    n_test_groups: int = 2
    horizon: int = 0
    embargo: int = 0

    def __post_init__(self) -> None:
        n = _positive_int(self.n_groups, "n_groups", 2)
        k = _positive_int(self.n_test_groups, "n_test_groups", 1)
        if k >= n:
            raise ValueError(f"n_test_groups must be smaller than n_groups, got {k} and {n}")
        object.__setattr__(self, "n_groups", n)
        object.__setattr__(self, "n_test_groups", k)
        object.__setattr__(self, "horizon", _positive_int(self.horizon, "horizon", 0))
        object.__setattr__(self, "embargo", _positive_int(self.embargo, "embargo", 0))

    @property
    def n_splits(self) -> int:
        """Number of train/test splits, ``C(N, k)``."""
        return math.comb(self.n_groups, self.n_test_groups)

    @property
    def n_paths(self) -> int:
        """Number of backtest paths, ``C(N - 1, k - 1) = k / N * C(N, k)``."""
        return math.comb(self.n_groups - 1, self.n_test_groups - 1)

    def group_bounds(self, n_obs: int) -> NDArray[np.int64]:
        """Start of every group and the end of the last, shape ``(N + 1,)``.

        Group ``g`` holds rows ``bounds[g]`` to ``bounds[g + 1] - 1``.
        """
        return _group_bounds(_positive_int(n_obs, "n_obs", self.n_groups), self.n_groups)

    def test_group_sets(self) -> list[tuple[int, ...]]:
        """Test groups of every split, in lexicographic order."""
        return list(itertools.combinations(range(self.n_groups), self.n_test_groups))

    def splits(self, n_obs: int, *, label_end: ArrayLike | None = None) -> list[CPCVSplit]:
        """Every split of ``n_obs`` observations, in the order of :meth:`test_group_sets`.

        Parameters
        ----------
        n_obs:
            Number of rows, in time order.
        label_end:
            Optional last row of each row's label span (e.g. the row at which a
            triple-barrier label is resolved), shape ``(n_obs,)``, with
            ``i <= label_end[i] < n_obs``. Replaces ``horizon``.
        """
        bounds = self.group_bounds(n_obs)
        end = _label_end(label_end, self.horizon, n_obs)
        rows = np.arange(n_obs, dtype=np.int64)
        out = []
        for groups in self.test_group_sets():
            in_test = np.zeros(n_obs, dtype=bool)
            purged = np.zeros(n_obs, dtype=bool)
            embargoed = np.zeros(n_obs, dtype=bool)
            for first, last in _test_blocks(groups, bounds):
                in_test[first : last + 1] = True
                # The block's labels cover rows first..span_end; a training row
                # overlaps them if it starts no later and ends no earlier.
                span_end = int(end[first : last + 1].max())
                purged |= (rows <= span_end) & (end >= first)
                embargoed[span_end + 1 : span_end + 1 + self.embargo] = True
            purged &= ~in_test
            embargoed &= ~in_test & ~purged
            out.append(
                CPCVSplit(
                    train=np.flatnonzero(~(in_test | purged | embargoed)),
                    test=np.flatnonzero(in_test),
                    test_groups=groups,
                    n_purged=int(purged.sum()),
                    n_embargoed=int(embargoed.sum()),
                )
            )
        return out

    def path_assignment(self) -> NDArray[np.int64]:
        """Split that supplies each group of each path, shape ``(n_paths, N)``.

        Group ``g`` is tested in ``n_paths`` splits; path ``p`` uses the
        ``p``-th of them in the order of :meth:`test_group_sets`, so every
        (split, test group) pair is used by exactly one path.
        """
        out = np.empty((self.n_paths, self.n_groups), dtype=np.int64)
        seen = np.zeros(self.n_groups, dtype=np.int64)
        for split, groups in enumerate(self.test_group_sets()):
            for g in groups:
                out[seen[g], g] = split
                seen[g] += 1
        return out

    def paths(self, n_obs: int, test_returns: Sequence[ArrayLike]) -> CPCVPaths:
        """Recombine per-split test returns into full-length backtest paths.

        Parameters
        ----------
        n_obs:
            Number of rows that were split.
        test_returns:
            One 1-D array per split, in the order of :meth:`splits`, holding the
            strategy's return on each test row of that split (in the order of
            ``split.test``), from a model trained on that split's training rows.
        """
        bounds = self.group_bounds(n_obs)
        group_sets = self.test_group_sets()
        if len(test_returns) != len(group_sets):
            raise ValueError(
                f"test_returns must hold one array per split ({len(group_sets)}), "
                f"got {len(test_returns)}"
            )
        # Cut each split's test array back into its groups.
        per_split: list[dict[int, NDArray[np.float64]]] = []
        for split, (groups, values) in enumerate(zip(group_sets, test_returns, strict=True)):
            arr = np.asarray(values, dtype=np.float64)
            expected = int(sum(bounds[g + 1] - bounds[g] for g in groups))
            if arr.shape != (expected,):
                raise ValueError(
                    f"test_returns[{split}] must have shape ({expected},), got {arr.shape}"
                )
            if not np.all(np.isfinite(arr)):
                raise ValueError(f"test_returns[{split}] contains NaN or infinite values")
            pieces: dict[int, NDArray[np.float64]] = {}
            offset = 0
            for g in groups:
                size = int(bounds[g + 1] - bounds[g])
                pieces[g] = arr[offset : offset + size]
                offset += size
            per_split.append(pieces)

        assignment = self.path_assignment()
        returns = np.empty((n_obs, self.n_paths), dtype=np.float64)
        for p in range(self.n_paths):
            for g in range(self.n_groups):
                returns[bounds[g] : bounds[g + 1], p] = per_split[assignment[p, g]][g]
        sharpe = np.array([sharpe_ratio(returns[:, p]) for p in range(self.n_paths)])
        return CPCVPaths(returns=returns, sharpe=sharpe, assignment=assignment)

    def iter_splits(
        self, n_obs: int, *, label_end: ArrayLike | None = None
    ) -> Iterator[tuple[NDArray[np.int64], NDArray[np.int64]]]:
        """``(train, test)`` row positions of every split."""
        for s in self.splits(n_obs, label_end=label_end):
            yield s.train, s.test

    # scikit-learn splitter protocol: lets the object be passed as ``cv=`` to
    # cross_validate, GridSearchCV and similar. Test sets overlap across
    # splits, so cross_val_predict (which needs a partition) rejects it.

    def split(
        self, X: Any, y: Any = None, groups: Any = None
    ) -> Iterator[tuple[NDArray[np.int64], NDArray[np.int64]]]:
        """``(train, test)`` positions for the rows of ``X``, which must be in time order.

        ``y`` and ``groups`` are accepted for compatibility and ignored; use
        ``horizon`` for overlapping labels, or :meth:`iter_splits` with
        ``label_end``.
        """
        yield from self.iter_splits(len(X))

    def get_n_splits(self, X: Any = None, y: Any = None, groups: Any = None) -> int:
        return self.n_splits
