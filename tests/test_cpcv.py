import math

import numpy as np
import pytest

from backtest_audit.cpcv import CombinatorialPurgedCV, CPCVPaths
from backtest_audit.stats import sharpe_ratio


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


@pytest.mark.parametrize(("n", "k", "phi"), [(6, 2, 5), (10, 2, 9), (5, 1, 1), (8, 4, 35)])
def test_number_of_paths(n, k, phi):
    cv = CombinatorialPurgedCV(n_groups=n, n_test_groups=k)
    assert cv.n_paths == phi == k * cv.n_splits // n
    assert cv.path_assignment().shape == (phi, n)


def test_each_split_and_test_group_is_used_by_exactly_one_path():
    cv = CombinatorialPurgedCV(n_groups=7, n_test_groups=3)
    a = cv.path_assignment()
    used = sorted((int(a[p, g]), g) for p in range(cv.n_paths) for g in range(7))
    expected = sorted((s, g) for s, groups in enumerate(cv.test_group_sets()) for g in groups)
    assert used == expected


def test_paths_rebuild_every_row_once():
    # Feeding each split its own test row numbers must give back 0..T-1 in
    # every path: each path covers each row exactly once, in time order.
    t = 47
    cv = CombinatorialPurgedCV(n_groups=6, n_test_groups=2, horizon=3, embargo=2)
    splits = cv.splits(t)
    res = cv.paths(t, [s.test.astype(float) for s in splits])
    assert res.returns.shape == (t, 5)
    for p in range(res.n_paths):
        np.testing.assert_array_equal(res.returns[:, p], np.arange(t))


def test_paths_use_the_assigned_split():
    t = 30
    cv = CombinatorialPurgedCV(n_groups=6, n_test_groups=2)
    splits = cv.splits(t)
    res = cv.paths(t, [np.full(s.test.size, float(i)) for i, s in enumerate(splits)])
    bounds = cv.group_bounds(t)
    for p in range(res.n_paths):
        for g in range(6):
            assert np.all(res.returns[bounds[g] : bounds[g + 1], p] == res.assignment[p, g])


def test_path_sharpe_ratios_and_summary():
    rng = np.random.default_rng(7)
    t = 600
    cv = CombinatorialPurgedCV(n_groups=6, n_test_groups=2)
    splits = cv.splits(t)
    res = cv.paths(t, [rng.normal(0.001, 0.01, s.test.size) for s in splits])
    for p in range(res.n_paths):
        assert res.sharpe[p] == pytest.approx(sharpe_ratio(res.returns[:, p]))
    assert res.mean_sharpe == pytest.approx(res.sharpe.mean())
    assert res.sharpe_std > 0
    assert 0.0 <= res.prob_loss <= 1.0
    assert "5 CPCV paths" in res.summary()
    d = res.to_dict()
    assert d["n_paths"] == 5 and len(d["sharpe"]) == 5


def test_single_path_has_zero_spread():
    t = 50
    cv = CombinatorialPurgedCV(n_groups=5, n_test_groups=1)
    rng = np.random.default_rng(0)
    res = cv.paths(t, [rng.normal(size=s.test.size) for s in cv.splits(t)])
    assert res.n_paths == 1 and res.sharpe_std == 0.0


def test_paths_reject_misshaped_returns():
    t = 30
    cv = CombinatorialPurgedCV(n_groups=6, n_test_groups=2)
    good = [np.zeros(s.test.size) for s in cv.splits(t)]
    with pytest.raises(ValueError, match="one array per split"):
        cv.paths(t, good[:-1])
    bad = list(good)
    bad[3] = np.zeros(bad[3].size + 1)
    with pytest.raises(ValueError, match=r"test_returns\[3\] must have shape \(10,\)"):
        cv.paths(t, bad)
    bad[3] = np.full(10, np.nan)
    with pytest.raises(ValueError, match="NaN or infinite"):
        cv.paths(t, bad)


def test_from_returns_matches_recombined_paths():
    rng = np.random.default_rng(3)
    t = 120
    cv = CombinatorialPurgedCV(n_groups=6, n_test_groups=2)
    res = cv.paths(t, [rng.normal(0.0, 0.01, s.test.size) for s in cv.splits(t)])
    again = CPCVPaths.from_returns(res.returns)
    np.testing.assert_array_equal(again.sharpe, res.sharpe)
    assert again.assignment is None
    assert again.summary() == res.summary()


def test_mean_returns_average_the_paths_row_by_row():
    m = np.array([[0.01, -0.01], [0.02, 0.0], [0.0, 0.03], [-0.01, 0.01]])
    paths = CPCVPaths.from_returns(m)
    np.testing.assert_allclose(paths.mean_returns, [0.0, 0.01, 0.015, 0.0])
    # Averaging diversifies: the ensemble's Sharpe ratio is not the mean of the paths'.
    assert sharpe_ratio(paths.mean_returns) != pytest.approx(paths.mean_sharpe)


def test_from_returns_accepts_a_single_path():
    paths = CPCVPaths.from_returns([0.01, -0.02, 0.03, 0.0])
    assert paths.n_paths == 1 and paths.returns.shape == (4, 1)


@pytest.mark.parametrize(
    ("returns", "match"),
    [
        (np.zeros((2, 3)), "at least 3 rows"),
        (np.zeros((5, 0)), "shape"),
        (np.zeros((2, 2, 2)), "shape"),
        (np.array([[0.0, 1.0], [np.nan, 0.0], [1.0, 2.0]]), "NaN"),
    ],
)
def test_from_returns_rejects_bad_input(returns, match):
    with pytest.raises(ValueError, match=match):
        CPCVPaths.from_returns(returns)


def test_split_follows_the_scikit_learn_protocol():
    x = np.zeros((40, 3))
    cv = CombinatorialPurgedCV(n_groups=5, n_test_groups=2, horizon=2, embargo=1)
    pairs = list(cv.split(x, np.zeros(40)))
    assert cv.get_n_splits(x) == len(pairs) == 10
    for (train, test), s in zip(pairs, cv.splits(40), strict=True):
        np.testing.assert_array_equal(train, s.train)
        np.testing.assert_array_equal(test, s.test)


def test_works_as_cv_argument_of_cross_validate():
    pytest.importorskip("sklearn")
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import cross_validate

    rng = np.random.default_rng(0)
    x = rng.normal(size=(300, 4))
    y = x @ np.array([1.0, -0.5, 0.0, 0.2]) + rng.normal(0, 0.1, 300)
    cv = CombinatorialPurgedCV(n_groups=6, n_test_groups=2, horizon=5)
    scores = cross_validate(Ridge(alpha=1.0), x, y, cv=cv, return_indices=True)
    assert scores["test_score"].shape == (15,)
    assert np.all(scores["test_score"] > 0.9)
    for train, s in zip(scores["indices"]["train"], cv.splits(300), strict=True):
        np.testing.assert_array_equal(train, s.train)


def _nearest_in_time_backtest(seed, purge, t=600, horizon=20):
    """Mean path Sharpe ratio of a model that leaks only through overlapping labels.

    Returns are i.i.d. noise. Row i's label is the sum of the next ``horizon``
    returns. The model predicts each test row with the label of the closest
    training row in time (what any model does on a feature that drifts slowly,
    such as a long moving average), and the strategy trades the next bar on
    the sign of that prediction.
    """
    rng = np.random.default_rng(seed)
    r = rng.normal(0.0, 0.01, size=t + horizon)
    cum = np.concatenate(([0.0], np.cumsum(r)))
    rows = np.arange(t)
    label = cum[rows + 1 + horizon] - cum[rows + 1]
    cv = CombinatorialPurgedCV(n_groups=10, n_test_groups=2, horizon=horizon if purge else 0)
    test_returns = []
    for s in cv.splits(t):
        nearest = s.train[np.abs(s.test[:, None] - s.train[None, :]).argmin(axis=1)]
        test_returns.append(np.sign(label[nearest]) * r[s.test + 1])
    return cv.paths(t, test_returns).mean_sharpe


def test_purging_removes_the_edge_that_overlapping_labels_fake():
    leaky = np.mean([_nearest_in_time_backtest(seed, purge=False) for seed in range(30)])
    purged = np.mean([_nearest_in_time_backtest(seed, purge=True) for seed in range(30)])
    # Without purging, the training labels next to each test block contain the
    # bar being traded: a per-bar Sharpe ratio near 0.05 (0.8 annualised) from
    # pure noise. Purged, no training label shares a bar with a test label, so
    # the expected Sharpe ratio is exactly 0. Each mean has a standard error of
    # about 0.007 over the 30 seeds.
    assert leaky > 0.03
    assert abs(purged) < 0.02


@pytest.mark.parametrize(("n", "k", "t"), [(6, 2, 61), (5, 1, 23), (8, 3, 101)])
def test_split_mean_returns_rebuilt_from_paths(n, k, t):
    cv = CombinatorialPurgedCV(n_groups=n, n_test_groups=k)
    rng = np.random.default_rng(n * k)
    test_returns = [rng.normal(size=s.test.size) for s in cv.splits(t)]
    means = cv.paths(t, test_returns).split_mean_returns()
    np.testing.assert_allclose(means, [r.mean() for r in test_returns], rtol=1e-12)


def test_nadeau_bengio_factor_by_hand():
    cv = CombinatorialPurgedCV(n_groups=6, n_test_groups=2)
    rng = np.random.default_rng(5)
    test_returns = [rng.normal(0.001, 0.01, size=s.test.size) for s in cv.splits(300)]
    paths = cv.paths(300, test_returns)
    means = np.array([r.mean() for r in test_returns])
    corrected = math.sqrt((1 / 15 + 2 / 4) * means.var(ddof=1))
    ensemble = paths.mean_returns
    iid = ensemble.std(ddof=1) / math.sqrt(300)
    assert paths.nadeau_bengio_factor() == pytest.approx(corrected / iid, rel=1e-12)


def test_nadeau_bengio_factor_grows_with_shared_split_effects():
    # Each split adds its own offset to every test row, as a model fitted on
    # that split's training data would: the splits disagree more than the rows.
    cv = CombinatorialPurgedCV(n_groups=8, n_test_groups=2)
    rng = np.random.default_rng(9)
    splits = cv.splits(800)
    plain = [rng.normal(0.0, 0.01, size=s.test.size) for s in splits]
    shifted = [r + rng.normal(0.0, 0.004) for r in plain]
    assert (
        cv.paths(800, shifted).nadeau_bengio_factor()
        > 2 * cv.paths(800, plain).nadeau_bengio_factor()
    )


def test_split_means_need_the_assignment():
    paths = CPCVPaths.from_returns(np.random.default_rng(0).normal(size=(50, 3)))
    with pytest.raises(ValueError, match="from_returns"):
        paths.split_mean_returns()
    with pytest.raises(ValueError, match="from_returns"):
        paths.nadeau_bengio_factor()
