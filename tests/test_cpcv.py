import math

import numpy as np
import pytest

from backtest_audit.cpcv import CombinatorialPurgedCV


def test_split_count_matches_lopez_de_prado_example():
    # N = 6, k = 2: 15 splits (Lopez de Prado 2018, figure 12.1).
    cv = CombinatorialPurgedCV(n_groups=6, n_test_groups=2)
    splits = cv.splits(60)
    assert cv.n_splits == 15 == len(splits)
    assert splits[0].test_groups == (0, 1)
    assert splits[-1].test_groups == (4, 5)


def test_group_bounds_put_the_remainder_in_the_first_groups():
    bounds = CombinatorialPurgedCV(n_groups=4, n_test_groups=1).group_bounds(10)
    np.testing.assert_array_equal(bounds, [0, 3, 6, 8, 10])


@pytest.mark.parametrize(("n", "k", "t"), [(6, 2, 60), (5, 1, 23), (8, 3, 101), (2, 1, 2)])
def test_train_and_test_partition_the_rows(n, k, t):
    cv = CombinatorialPurgedCV(n_groups=n, n_test_groups=k)
    bounds = cv.group_bounds(t)
    for s in cv.splits(t):
        np.testing.assert_array_equal(np.union1d(s.train, s.test), np.arange(t))
        assert np.intersect1d(s.train, s.test).size == 0
        assert s.test.size == sum(bounds[g + 1] - bounds[g] for g in s.test_groups)


def test_every_group_is_tested_comb_n_minus_1_k_minus_1_times():
    cv = CombinatorialPurgedCV(n_groups=7, n_test_groups=3)
    counts = np.zeros(7, dtype=int)
    for groups in cv.test_group_sets():
        counts[list(groups)] += 1
    assert np.all(counts == math.comb(6, 2))


def test_single_test_group_is_unshuffled_k_fold():
    cv = CombinatorialPurgedCV(n_groups=5, n_test_groups=1)
    tests = [test for _, test in cv.iter_splits(50)]
    for g, test in enumerate(tests):
        np.testing.assert_array_equal(test, np.arange(10 * g, 10 * (g + 1)))


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"n_groups": 1}, "n_groups must be at least 2"),
        ({"n_groups": 4, "n_test_groups": 4}, "smaller than n_groups"),
        ({"n_test_groups": 0}, "n_test_groups must be at least 1"),
        ({"n_groups": 6.0}, "n_groups must be an integer"),
        ({"n_groups": True}, "n_groups must be an integer"),
    ],
)
def test_invalid_configuration_is_rejected(kwargs, match):
    with pytest.raises(ValueError, match=match):
        CombinatorialPurgedCV(**kwargs)


def test_fewer_rows_than_groups_is_rejected():
    with pytest.raises(ValueError, match="n_obs must be at least 6"):
        CombinatorialPurgedCV().splits(5)
