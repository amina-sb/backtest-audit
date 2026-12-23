import math

import numpy as np
import pytest

from backtest_audit.cpcv import CombinatorialPurgedCV


def _overlapping_train_rows(train, test, end):
    """Brute force: training rows whose span [i, end[i]] meets any test row's span."""
    bad = []
    for i in train:
        if any(i <= end[j] and end[i] >= j for j in test):
            bad.append(i)
    return bad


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


@pytest.mark.parametrize(("n", "k", "horizon"), [(6, 2, 3), (5, 1, 7), (6, 3, 1), (4, 2, 15)])
def test_purged_training_rows_never_share_label_bars_with_the_test_set(n, k, horizon):
    t = 60
    cv = CombinatorialPurgedCV(n_groups=n, n_test_groups=k, horizon=horizon)
    end = np.minimum(np.arange(t) + horizon, t - 1)
    unpurged = CombinatorialPurgedCV(n_groups=n, n_test_groups=k).splits(t)
    for s, full in zip(cv.splits(t), unpurged, strict=True):
        assert _overlapping_train_rows(s.train, s.test, end) == []
        # Purging removes exactly the overlapping rows, nothing more.
        removed = np.setdiff1d(full.train, s.train)
        np.testing.assert_array_equal(removed, _overlapping_train_rows(full.train, s.test, end))
        assert s.n_purged == removed.size


def test_horizon_purges_rows_on_both_sides_of_the_test_block():
    # 30 rows, 3 groups of 10, test = middle group, 4-bar labels. Before the
    # block, rows 6-9 have labels ending inside it. After it, the test labels
    # run to row 19 + 4 = 23, so rows 20-23 start inside that span.
    s = CombinatorialPurgedCV(n_groups=3, n_test_groups=1, horizon=4).splits(30)[1]
    np.testing.assert_array_equal(s.test, np.arange(10, 20))
    np.testing.assert_array_equal(s.train, np.r_[0:6, 24:30])
    assert s.n_purged == 8


def test_adjacent_test_groups_are_purged_as_one_block():
    cv = CombinatorialPurgedCV(n_groups=4, n_test_groups=2, horizon=2)
    s = next(s for s in cv.splits(40) if s.test_groups == (1, 2))
    np.testing.assert_array_equal(s.train, np.r_[0:8, 32:40])


def test_label_end_replaces_the_horizon():
    t = 40
    rng = np.random.default_rng(3)
    end = np.minimum(np.arange(t) + rng.integers(0, 6, size=t), t - 1)
    cv = CombinatorialPurgedCV(n_groups=5, n_test_groups=2, horizon=30)
    for s in cv.splits(t, label_end=end):
        assert _overlapping_train_rows(s.train, s.test, end) == []
        assert s.train.size > 0


def test_label_end_as_whole_floats_is_accepted():
    end = np.minimum(np.arange(20) + 2, 19).astype(float)
    a = CombinatorialPurgedCV(n_groups=4, n_test_groups=1).splits(20, label_end=end)
    b = CombinatorialPurgedCV(n_groups=4, n_test_groups=1, horizon=2).splits(20)
    for x, y in zip(a, b, strict=True):
        np.testing.assert_array_equal(x.train, y.train)


@pytest.mark.parametrize(
    ("end", "match"),
    [
        (np.arange(10)[:-1], r"shape \(10,\)"),
        (np.r_[np.arange(9), 7], r"label_end\[9\] = 7 is before its own row"),
        (np.arange(10) + 1, r"label_end\[9\] = 10 is past the last row"),
        (np.arange(10) + 0.5, "integer row positions"),
    ],
)
def test_invalid_label_end_is_rejected(end, match):
    with pytest.raises(ValueError, match=match):
        CombinatorialPurgedCV(n_groups=5, n_test_groups=1).splits(10, label_end=end)


@pytest.mark.parametrize("name", ["horizon", "embargo"])
def test_negative_horizon_or_embargo_is_rejected(name):
    with pytest.raises(ValueError, match=f"{name} must be at least 0"):
        CombinatorialPurgedCV(**{name: -1})


def test_embargo_drops_rows_after_the_label_span_of_each_block():
    # Test = middle group (rows 10-19); labels end at row 23, so the embargo
    # of 3 drops rows 24-26 and leaves the rows before the block alone.
    s = CombinatorialPurgedCV(n_groups=3, n_test_groups=1, horizon=4, embargo=3).splits(30)[1]
    np.testing.assert_array_equal(s.train, np.r_[0:6, 27:30])
    assert (s.n_purged, s.n_embargoed) == (8, 3)


def test_embargo_without_purging_starts_right_after_the_block():
    cv = CombinatorialPurgedCV(n_groups=5, n_test_groups=2, embargo=2)
    s = next(s for s in cv.splits(50) if s.test_groups == (0, 2))
    np.testing.assert_array_equal(s.train, np.r_[12:20, 32:50])
    assert (s.n_purged, s.n_embargoed) == (0, 4)


def test_embargo_is_cut_at_the_next_test_block_and_the_last_row():
    cv = CombinatorialPurgedCV(n_groups=4, n_test_groups=2, embargo=15)
    s = next(s for s in cv.splits(40) if s.test_groups == (1, 3))
    # After group 1 (rows 10-19) the embargo would reach row 34, but rows
    # 30-39 are test rows; after group 3 there is nothing left to drop.
    np.testing.assert_array_equal(s.train, np.arange(10))
    assert s.n_embargoed == 10
