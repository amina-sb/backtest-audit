"""Combinatorial purged cross-validation (CPCV).

A walk-forward backtest of a fitted model produces one out-of-sample path, so
its Sharpe ratio is a single draw. CPCV (Lopez de Prado 2018, ch. 12) cuts the
``T`` observations into ``N`` contiguous groups and uses every choice of ``k``
groups as the test set, training on the rest. That gives ``C(N, k)`` splits in
which every group is tested ``C(N - 1, k - 1)`` times.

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
from numpy.typing import NDArray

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
    """

    train: NDArray[np.int64]
    test: NDArray[np.int64]
    test_groups: tuple[int, ...]


def _positive_int(value: object, name: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}, got {value}")
    return int(value)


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
    """

    n_groups: int = 6
    n_test_groups: int = 2

    def __post_init__(self) -> None:
        n = _positive_int(self.n_groups, "n_groups", 2)
        k = _positive_int(self.n_test_groups, "n_test_groups", 1)
        if k >= n:
            raise ValueError(f"n_test_groups must be smaller than n_groups, got {k} and {n}")
        object.__setattr__(self, "n_groups", n)
        object.__setattr__(self, "n_test_groups", k)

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

    def splits(self, n_obs: int) -> list[CPCVSplit]:
        """Every split of ``n_obs`` observations, in the order of :meth:`test_group_sets`."""
        bounds = self.group_bounds(n_obs)
        out = []
        for groups in self.test_group_sets():
            in_test = np.zeros(n_obs, dtype=bool)
            for g in groups:
                in_test[bounds[g] : bounds[g + 1]] = True
            out.append(
                CPCVSplit(
                    train=np.flatnonzero(~in_test),
                    test=np.flatnonzero(in_test),
                    test_groups=groups,
                )
            )
        return out

    def iter_splits(self, n_obs: int) -> Iterator[tuple[NDArray[np.int64], NDArray[np.int64]]]:
        """``(train, test)`` row positions of every split."""
        for s in self.splits(n_obs):
            yield s.train, s.test
