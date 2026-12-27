import itertools
import math

import numpy as np
import pytest
from scipy.stats import rankdata

from backtest_audit import pbo as pbo_module
from backtest_audit.pbo import (
    _rank_of_selected,
    _select_best,
    probability_of_backtest_overfitting,
)


def _sharpe_cols(x: np.ndarray) -> np.ndarray:
    return x.mean(axis=0) / x.std(axis=0, ddof=1)


def test_anti_persistent_strategies_are_always_overfit():
    # Two strategies whose performance flips between the two halves of the
    # sample: whichever wins in-sample is the loser out-of-sample.
    rng = np.random.default_rng(0)
    t = 200
    noise = rng.normal(0, 0.001, size=(t, 2))
    drift = np.zeros((t, 2))
    drift[: t // 2, 0], drift[t // 2 :, 0] = 0.01, -0.01
    drift[: t // 2, 1], drift[t // 2 :, 1] = -0.01, 0.01
    res = probability_of_backtest_overfitting(drift + noise, n_splits=2)
    assert res.n_combinations == 2
    assert res.pbo == 1.0
    assert res.prob_oos_loss == 1.0
    np.testing.assert_allclose(res.logits, math.log((1 / 3) / (2 / 3)))


def test_genuine_edge_has_zero_pbo():
    rng = np.random.default_rng(1)
    m = rng.normal(0, 0.01, size=(2_000, 50))
    m[:, 3] += 0.0015
    res = probability_of_backtest_overfitting(m)
    assert res.n_combinations == math.comb(16, 8)
    assert res.pbo < 0.01
    assert res.selection_frequency[3] > 0.99
    assert res.prob_oos_loss < 0.01


def test_pure_noise_pbo_is_around_one_half():
    pbos = []
    for seed in range(12):
        rng = np.random.default_rng(100 + seed)
        pbos.append(
            probability_of_backtest_overfitting(rng.normal(0, 0.01, (600, 30)), n_splits=8).pbo
        )
    assert 0.35 < float(np.mean(pbos)) < 0.65


def test_vectorised_sharpe_path_matches_generic_metric_path():
    rng = np.random.default_rng(2)
    m = rng.normal(0.0002, 0.01, size=(301, 12))  # uneven block sizes on purpose
    fast = probability_of_backtest_overfitting(m, n_splits=8)
    slow = probability_of_backtest_overfitting(m, n_splits=8, metric=_sharpe_cols)
    np.testing.assert_allclose(fast.logits, slow.logits)
    np.testing.assert_allclose(fast.is_performance, slow.is_performance)
    np.testing.assert_allclose(fast.oos_performance, slow.oos_performance)
    np.testing.assert_array_equal(fast.selected, slow.selected)
    assert fast.pbo == slow.pbo


def test_rank_of_selected_matches_rankdata_with_ties():
    rng = np.random.default_rng(5)
    perf = rng.integers(0, 6, size=(400, 9)).astype(float)  # many ties
    best = rng.integers(0, 9, size=400)
    expected = rankdata(perf, method="average", axis=1)[np.arange(400), best]
    np.testing.assert_array_equal(_rank_of_selected(perf, best), expected)


def test_logits_match_a_direct_implementation_of_cscv():
    # Integer-valued returns give exactly tied OOS Sharpe ratios in some splits.
    rng = np.random.default_rng(6)
    m = rng.integers(-3, 4, size=(120, 7)).astype(float)
    res = probability_of_backtest_overfitting(m, n_splits=6, metric=lambda r: r.sum(axis=0))
    blocks = np.array_split(np.arange(120), 6)
    expected = []
    for combo in itertools.combinations(range(6), 3):
        is_rows = np.concatenate([blocks[j] for j in combo])
        oos_rows = np.concatenate([blocks[j] for j in range(6) if j not in combo])
        best = int(np.argmax(m[is_rows].sum(axis=0)))
        w = rankdata(m[oos_rows].sum(axis=0))[best] / 8.0
        expected.append(math.log(w / (1 - w)))
    np.testing.assert_allclose(res.logits, expected)


def test_custom_metric_total_return():
    rng = np.random.default_rng(3)
    m = rng.normal(0, 0.01, size=(400, 8))
    m[:, 0] += 0.004
    res = probability_of_backtest_overfitting(m, n_splits=4, metric=lambda x: x.sum(axis=0))
    assert res.pbo == 0.0
    assert set(res.selected.tolist()) == {0}


def test_result_shapes_and_degradation_fit():
    rng = np.random.default_rng(4)
    m = rng.normal(0, 0.01, size=(500, 20))
    res = probability_of_backtest_overfitting(m, n_splits=6)
    n = math.comb(6, 3)
    for arr in (res.logits, res.is_performance, res.oos_performance, res.selected):
        assert arr.shape == (n,)
    assert res.selection_frequency.sum() == pytest.approx(1.0)
    slope, intercept = np.polyfit(res.is_performance, res.oos_performance, 1)
    assert res.degradation_slope == pytest.approx(slope)
    assert res.degradation_intercept == pytest.approx(intercept)
    # with noise, IS winners do not keep their edge OOS
    assert res.degradation_slope < 1.0


def test_works_with_pandas_dataframe():
    pd = pytest.importorskip("pandas")
    rng = np.random.default_rng(5)
    df = pd.DataFrame(rng.normal(0, 0.01, size=(300, 5)), columns=list("abcde"))
    res = probability_of_backtest_overfitting(df, n_splits=4)
    assert 0.0 <= res.pbo <= 1.0


@pytest.mark.parametrize(
    "shape,kwargs,match",
    [
        ((100,), {}, "2-D"),
        ((100, 1), {}, "at least 2"),
        ((100, 3), {"n_splits": 5}, "even"),
        ((100, 3), {"n_splits": 0}, "even"),
        ((20, 3), {"n_splits": 16}, "too short"),
    ],
)
def test_validation(shape, kwargs, match):
    with pytest.raises(ValueError, match=match):
        probability_of_backtest_overfitting(np.ones(shape), **kwargs)


def test_nan_and_constant_columns_rejected():
    rng = np.random.default_rng(6)
    m = rng.normal(size=(100, 3))
    m[5, 1] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        probability_of_backtest_overfitting(m, n_splits=4)
    m = rng.normal(size=(100, 3))
    m[:, 2] = 0.001
    with pytest.raises(ValueError, match="zero variance"):
        probability_of_backtest_overfitting(m, n_splits=4)


compiled = pytest.mark.skipif(pbo_module._cscv is None, reason="built without the C++ core")


@compiled
@pytest.mark.parametrize(
    ("t", "n", "s"), [(40, 2, 2), (97, 7, 6), (1_000, 30, 10), (2_520, 200, 12), (500, 5, 16)]
)
def test_compiled_and_numpy_backends_agree(t, n, s):
    rng = np.random.default_rng(t + n + s)
    m = rng.normal(0.0003, 0.01, size=(t, n))
    m[:, 0] += 0.001  # a real edge somewhere, so selection is not pure noise
    fast = probability_of_backtest_overfitting(m, n_splits=s, backend="cpp")
    ref = probability_of_backtest_overfitting(m, n_splits=s, backend="numpy")
    assert (fast.backend, ref.backend) == ("cpp", "numpy")
    np.testing.assert_array_equal(fast.selected, ref.selected)
    np.testing.assert_allclose(fast.logits, ref.logits, rtol=0, atol=1e-12)
    np.testing.assert_allclose(fast.is_performance, ref.is_performance, rtol=1e-10)
    np.testing.assert_allclose(fast.oos_performance, ref.oos_performance, rtol=1e-10)
    assert fast.pbo == ref.pbo
    assert fast.prob_oos_loss == ref.prob_oos_loss


@compiled
def test_compiled_backend_shares_ranks_on_ties():
    rng = np.random.default_rng(3)
    base = rng.uniform(0.5, 1.5, size=(64, 1))
    m = np.hstack([base, base, -base, rng.normal(0, 1, size=(64, 2))])
    fast = probability_of_backtest_overfitting(m, n_splits=8, backend="cpp")
    ref = probability_of_backtest_overfitting(m, n_splits=8, backend="numpy")
    np.testing.assert_array_equal(fast.selected, ref.selected)
    np.testing.assert_allclose(fast.logits, ref.logits, rtol=0, atol=1e-12)


@compiled
def test_backends_agree_on_copies_rescaled_by_a_power_of_two():
    # 2x and 0.5x leverage copies of trial 0 have the same Sharpe ratio, and the
    # scaling is exact in binary, so they tie exactly in both backends. Other
    # factors give last-bit near-ties (docs/design.md, section 3).
    rng = np.random.default_rng(12)
    m = rng.normal(0.0003, 0.01, size=(600, 5))
    m[:, 0] += 0.0008
    m = np.hstack([m, 2.0 * m[:, :1], 0.5 * m[:, :1]])
    fast = probability_of_backtest_overfitting(m, n_splits=10, backend="cpp")
    ref = probability_of_backtest_overfitting(m, n_splits=10, backend="numpy")
    np.testing.assert_array_equal(fast.selected, ref.selected)
    np.testing.assert_allclose(fast.logits, ref.logits, rtol=0, atol=1e-12)
    assert not np.isin(fast.selected, [5, 6]).any()  # the first of the tied copies wins
    assert fast.pbo == ref.pbo


def test_select_best_takes_first_value_within_tolerance_of_maximum():
    perf = np.array([[0.10, 0.30, 0.30 - 1e-12, 0.2], [0.5, 0.1, 0.5 + 1e-12, 0.2]])
    np.testing.assert_array_equal(_select_best(perf, 0.0), [1, 2])
    np.testing.assert_array_equal(_select_best(perf, 1e-9), [1, 0])
    np.testing.assert_array_equal(_select_best(perf, 0.25), [0, 0])


def test_rank_of_selected_with_tolerance_shares_rank_with_near_ties():
    perf = np.array([[0.1, 0.2, 0.2 + 1e-12, 0.2 - 1e-12, 0.4]])
    best = np.array([1])
    # Exact: 0.1 and 0.2 - 1e-12 are below, 0.2 is alone at rank 3.
    assert _rank_of_selected(perf, best)[0] == 3.0
    # Within 1e-9, ranks 2, 3 and 4 are shared.
    assert _rank_of_selected(perf, best, 1e-9)[0] == 3.0
    best = np.array([2])
    assert _rank_of_selected(perf, best)[0] == 4.0
    assert _rank_of_selected(perf, best, 1e-9)[0] == 3.0


@pytest.mark.parametrize("backend", ["cpp", "numpy"])
@pytest.mark.parametrize("factor", [1.5, 0.7, 3.0])
def test_rescaled_copy_counts_as_a_tie(backend, factor):
    # A copy at different leverage has the same Sharpe ratio; computed values
    # differ in the last bits unless the factor is a power of two. With the
    # default tolerance it must change nothing compared with an exact copy.
    if backend == "cpp" and pbo_module._cscv is None:
        pytest.skip("built without the C++ core")
    rng = np.random.default_rng(5)
    m = rng.normal(0.0002, 0.01, size=(1_000, 6))
    rescaled, identical = m.copy(), m.copy()
    rescaled[:, 1] = factor * m[:, 0]
    identical[:, 1] = m[:, 0]
    got = probability_of_backtest_overfitting(rescaled, n_splits=12, backend=backend)
    want = probability_of_backtest_overfitting(identical, n_splits=12, backend=backend)
    np.testing.assert_array_equal(got.selected, want.selected)
    np.testing.assert_array_equal(got.logits, want.logits)
    assert got.pbo == want.pbo
    exact = probability_of_backtest_overfitting(
        rescaled, n_splits=12, backend=backend, tie_tolerance=0.0
    )
    assert np.any(exact.selected != want.selected) or np.any(exact.logits != want.logits)


@compiled
@pytest.mark.parametrize("tol", [1e-9, 0.02])
def test_backends_agree_for_any_tolerance(tol):
    # Without a tolerance the 1.5x copy makes the backends disagree wherever
    # it and trial 0 lead; that case is the reason for the tolerance.
    rng = np.random.default_rng(17)
    m = rng.normal(0.0003, 0.01, size=(600, 12))
    m[:, 3] = 1.5 * m[:, 0]
    fast = probability_of_backtest_overfitting(m, n_splits=10, backend="cpp", tie_tolerance=tol)
    ref = probability_of_backtest_overfitting(m, n_splits=10, backend="numpy", tie_tolerance=tol)
    np.testing.assert_array_equal(fast.selected, ref.selected)
    np.testing.assert_allclose(fast.logits, ref.logits, rtol=0, atol=1e-12)
    assert fast.pbo == ref.pbo


def test_tolerance_applies_to_custom_metrics():
    rng = np.random.default_rng(8)
    m = rng.normal(0.0, 0.01, size=(200, 4))
    m[:, 1] = m[:, 0] + 1e-13  # total return ties with trial 0 within 1e-9

    def total(x):
        return x.sum(axis=0)

    res = probability_of_backtest_overfitting(m, n_splits=4, metric=total)
    assert 1 not in res.selected


@pytest.mark.parametrize("tol", [-1e-9, float("nan"), float("inf")])
def test_tie_tolerance_is_checked(tol):
    m = np.random.default_rng(0).normal(size=(100, 3))
    with pytest.raises(ValueError, match="tie_tolerance"):
        probability_of_backtest_overfitting(m, n_splits=4, tie_tolerance=tol)


@compiled
def test_compiled_backend_rejects_constant_columns_like_numpy():
    m = np.random.default_rng(0).normal(size=(100, 4))
    m[:, 2] = 0.01
    for backend in ("cpp", "numpy"):
        with pytest.raises(ValueError, match="zero variance"):
            probability_of_backtest_overfitting(m, n_splits=4, backend=backend)


@compiled
@pytest.mark.parametrize("n_jobs", [2, 3, -1])
def test_threads_do_not_change_compiled_results(n_jobs):
    rng = np.random.default_rng(7)
    m = rng.normal(0.0002, 0.01, size=(1_001, 20))
    m[:, 5] = 1.5 * m[:, 4]  # a near-tie, resolved by the tolerance
    one = probability_of_backtest_overfitting(m, n_splits=12, backend="cpp")
    many = probability_of_backtest_overfitting(m, n_splits=12, backend="cpp", n_jobs=n_jobs)
    np.testing.assert_array_equal(many.logits, one.logits)
    np.testing.assert_array_equal(many.is_performance, one.is_performance)
    np.testing.assert_array_equal(many.oos_performance, one.oos_performance)
    np.testing.assert_array_equal(many.selected, one.selected)


@compiled
def test_threads_report_zero_variance_like_one_thread():
    m = np.random.default_rng(0).normal(size=(120, 4))
    m[30:90, 2] = 0.0  # flat on blocks 3-8 of 12: two splits fail
    for n_jobs in (1, 4):
        with pytest.raises(ValueError, match="zero variance"):
            probability_of_backtest_overfitting(m, n_splits=12, backend="cpp", n_jobs=n_jobs)


@pytest.mark.parametrize("n_jobs", [0, -2, 1.5, True, "4"])
def test_n_jobs_is_checked(n_jobs):
    m = np.random.default_rng(0).normal(size=(100, 3))
    with pytest.raises(ValueError, match="n_jobs"):
        probability_of_backtest_overfitting(m, n_splits=4, n_jobs=n_jobs)


def test_numpy_backend_accepts_n_jobs():
    m = np.random.default_rng(0).normal(size=(100, 3))
    one = probability_of_backtest_overfitting(m, n_splits=4, backend="numpy")
    two = probability_of_backtest_overfitting(m, n_splits=4, backend="numpy", n_jobs=2)
    np.testing.assert_array_equal(two.logits, one.logits)


@compiled
@pytest.mark.parametrize("value", [0.0, 0.004, -0.02])
@pytest.mark.parametrize("n_splits", [8, 12, 16])
def test_backends_reject_a_constant_half_alike(n_splits, value):
    # A configuration that does not trade (0.0) or earns a fixed rate on half
    # of the blocks has zero variance in the splits where those blocks form
    # one side. Both backends used to miss some of these: sums need not
    # cancel to exactly zero.
    for seed in range(10):
        rng = np.random.default_rng(seed)
        m = rng.normal(size=(10 * n_splits, 5))
        for b in rng.choice(n_splits, n_splits // 2, replace=False):
            m[10 * b : 10 * (b + 1), 1] = value
        for backend in ("cpp", "numpy"):
            with pytest.raises(ValueError, match="zero variance"):
                probability_of_backtest_overfitting(m, n_splits=n_splits, backend=backend)


@pytest.mark.parametrize("value", [0.003, -0.0007, 0.1, 1 / 3])
def test_numpy_backend_rejects_a_half_constant_at_a_nonzero_value(value):
    # A configuration earning a fixed rate on blocks 3-8 of 12. Its variance
    # in the two splits with those blocks on one side is round-off of either
    # sign; before the exact check, 0.1 returned Sharpe ratios near 7e7.
    for seed in range(20):
        m = np.random.default_rng(seed).normal(0.0, 0.01, size=(120, 4))
        m[30:90, 2] = value
        with pytest.raises(ValueError, match="zero variance"):
            probability_of_backtest_overfitting(m, n_splits=12, backend="numpy")


def test_halves_mixing_constant_values_are_accepted():
    # Constant on every block, at three values in rotation: no half of 6
    # blocks holds a single value, so every split has a real variance.
    m = np.random.default_rng(0).normal(0.0, 0.01, size=(120, 4))
    m[:, 3] = np.repeat(np.arange(12) % 3 * 0.001, 10)
    res = probability_of_backtest_overfitting(m, n_splits=12, backend="numpy")
    assert np.all(res.selected == 3)
    assert np.all(np.abs(res.is_performance) < 10.0)
    # Two values on 6 blocks each: the split with blocks 0-5 IS is constant
    # on both sides.
    m[:60, 1], m[60:, 1] = 0.002, -0.001
    with pytest.raises(ValueError, match="zero variance"):
        probability_of_backtest_overfitting(m, n_splits=12, backend="numpy")


@compiled
def test_backends_agree_on_halves_mixing_constant_values():
    m = np.random.default_rng(3).normal(0.0, 0.01, size=(160, 6))
    m[:, 2] = np.repeat(np.arange(16) % 3 * 0.001, 10)  # three values in rotation
    m[:70, 4] = 0.0  # flat on 7 of 16 blocks: never a whole half
    cpp = probability_of_backtest_overfitting(m, n_splits=16, backend="cpp")
    ref = probability_of_backtest_overfitting(m, n_splits=16, backend="numpy")
    np.testing.assert_array_equal(cpp.selected, ref.selected)
    np.testing.assert_allclose(cpp.logits, ref.logits, rtol=0, atol=1e-12)
    np.testing.assert_allclose(cpp.oos_performance, ref.oos_performance, rtol=0, atol=1e-10)


def test_active_blocks_marks_the_largest_constant_group():
    m = np.random.default_rng(0).normal(size=(80, 4))
    m[:30, 0] = 0.5  # blocks 0-2 of 8: too few for a constant half
    m[:40, 1] = 0.25  # blocks 0-3: exactly half
    m[:40, 2], m[40:, 2] = 0.0, 1.0  # two groups of 4 blocks
    m[:, 3] = 0.0
    m[:10, 3] = 0.5  # one block at 0.5, seven at 0
    blocks = [np.asarray(b) for b in np.array_split(np.arange(80), 8)]
    active = pbo_module._active_blocks(pbo_module._block_stats(m, blocks))
    assert active is not None
    np.testing.assert_array_equal(active[:, 0], 1.0)
    np.testing.assert_array_equal(active[:, 1], [0, 0, 0, 0, 1, 1, 1, 1])
    np.testing.assert_array_equal(active[:, 2], [0, 0, 0, 0, 1, 1, 1, 1])
    np.testing.assert_array_equal(active[:, 3], [1, 0, 0, 0, 0, 0, 0, 0])
    m[:, 1:] = np.random.default_rng(1).normal(size=(80, 3))
    assert pbo_module._active_blocks(pbo_module._block_stats(m, blocks)) is None


def test_auto_backend_uses_numpy_for_custom_metrics():
    m = np.random.default_rng(0).normal(size=(100, 4))
    res = probability_of_backtest_overfitting(m, n_splits=4, metric=lambda x: x.sum(axis=0))
    assert res.backend == "numpy"


def test_auto_backend_falls_back_without_the_compiled_core(monkeypatch):
    monkeypatch.setattr(pbo_module, "_cscv", None)
    m = np.random.default_rng(0).normal(size=(100, 4))
    assert probability_of_backtest_overfitting(m, n_splits=4).backend == "numpy"
    with pytest.raises(RuntimeError, match="without the compiled core"):
        probability_of_backtest_overfitting(m, n_splits=4, backend="cpp")


def test_backend_argument_is_checked():
    m = np.random.default_rng(0).normal(size=(100, 4))
    with pytest.raises(ValueError, match="backend must be"):
        probability_of_backtest_overfitting(m, n_splits=4, backend="fortran")  # type: ignore[arg-type]
    if pbo_module._cscv is not None:
        with pytest.raises(ValueError, match="only the default Sharpe-ratio metric"):
            probability_of_backtest_overfitting(
                m, n_splits=4, metric=lambda x: x.sum(axis=0), backend="cpp"
            )
