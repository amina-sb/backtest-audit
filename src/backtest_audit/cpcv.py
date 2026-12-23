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
further ``h`` training rows after the end of each test block's label span.

Reference
---------
Lopez de Prado, M. (2018). *Advances in Financial Machine Learning*. Wiley.
Chapters 7 (purging and embargo) and 12 (CPCV).
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

__all__ = ["CPCVSplit", "CombinatorialPurgedCV"]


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

    def group_bounds(self, n_obs: int) -> NDArray[np.int64]:
        """Start of every group and the end of the last, shape ``(N + 1,)``.

        Group ``g`` holds rows ``bounds[g]`` to ``bounds[g + 1] - 1``.
        """
        n_obs = _positive_int(n_obs, "n_obs", self.n_groups)
        size, extra = divmod(n_obs, self.n_groups)
        lengths = np.full(self.n_groups, size, dtype=np.int64)
        lengths[:extra] += 1
        return np.concatenate(([0], np.cumsum(lengths)))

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

    def iter_splits(
        self, n_obs: int, *, label_end: ArrayLike | None = None
    ) -> Iterator[tuple[NDArray[np.int64], NDArray[np.int64]]]:
        """``(train, test)`` row positions of every split."""
        for s in self.splits(n_obs, label_end=label_end):
            yield s.train, s.test
