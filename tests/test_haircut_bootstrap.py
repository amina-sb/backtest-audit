import numpy as np
import pytest

from backtest_audit.hac import sharpe_hac_standard_error
from backtest_audit.haircut import adjust_pvalues, maxt_adjusted_pvalues
from backtest_audit.haircut_bootstrap import (
    bootstrap_haircut_sharpe_ratios,
    bootstrap_maxt_adjusted_pvalues,
)


def returns(t=1000, n=10, rho=0.0, edge=(), seed=0):
    rng = np.random.default_rng(seed)
    x = np.sqrt(1.0 - rho) * rng.standard_normal((t, n))
    x += np.sqrt(rho) * rng.standard_normal((t, 1))
    x *= 0.01
    for j, mu in enumerate(edge):
        x[:, j] += mu
    return x


def test_pvalues_lie_on_the_bootstrap_grid():
    b = 499
    p = bootstrap_maxt_adjusted_pvalues(returns(edge=(0.001,)), n_boot=b)
    k = p * (b + 1) - 1
    np.testing.assert_allclose(k, np.round(k), atol=1e-9)
    assert np.all((p >= 1 / (b + 1)) & (p <= 1.0))


def test_adjusted_is_never_below_raw_and_haircut_never_grows():
    x = returns(n=20, rho=0.5, edge=(0.0012, -0.0008, 0.0004))
    res = bootstrap_haircut_sharpe_ratios(x, n_boot=999)
    assert np.all(res.adjusted_p_value >= res.p_value)
    assert np.all(np.abs(res.haircut_sharpe) <= np.abs(res.sharpe))
    nonzero = res.haircut_sharpe != 0
    assert np.all(np.sign(res.haircut_sharpe[nonzero]) == np.sign(res.sharpe[nonzero]))
    assert res.method == "bootstrap_maxt"
    assert res.n_tests == 20


def test_stepdown_is_never_above_single_step_and_keeps_the_best():
    x = returns(n=30, rho=0.6, edge=(0.0015, 0.0010, 0.0008))
    single = bootstrap_maxt_adjusted_pvalues(x, n_boot=999, seed=3)
    stepdown = bootstrap_maxt_adjusted_pvalues(x, n_boot=999, seed=3, step_down=True)
    assert np.all(stepdown <= single)
    t = np.abs(x.mean(0) / x.std(0, ddof=1))
    best = int(np.argmax(t))
    assert stepdown[best] == single[best]
    # Monotone in the rank of |t|.
    order = np.argsort(-t)
    assert np.all(np.diff(stepdown[order]) >= 0)


def test_copies_at_different_leverage_need_no_adjustment():
    base = returns(n=1, edge=(0.0006,), seed=4)
    x = base * np.array([1.0, 2.0, 0.5, 3.0])
    res = bootstrap_haircut_sharpe_ratios(x, n_boot=999)
    assert 0.01 < res.p_value[0] < 0.5
    np.testing.assert_allclose(res.adjusted_p_value, res.p_value[0])
    np.testing.assert_allclose(res.haircut_sharpe, res.sharpe)


def test_single_column_gets_its_own_bootstrap_pvalue():
    x = returns(n=1, edge=(0.0005,), seed=5)
    res = bootstrap_haircut_sharpe_ratios(x, n_boot=999)
    np.testing.assert_array_equal(res.adjusted_p_value, res.p_value)
    np.testing.assert_allclose(res.haircut_sharpe, res.sharpe)
    one_d = bootstrap_maxt_adjusted_pvalues(x[:, 0], n_boot=999)
    np.testing.assert_array_equal(one_d, res.adjusted_p_value)


def test_independent_columns_are_close_to_sidak():
    x = returns(t=2000, n=10, edge=(0.0005,), seed=6)
    res = bootstrap_haircut_sharpe_ratios(x, n_boot=4000)
    sidak = adjust_pvalues(res.p_value, "sidak")
    # Over 12 seeds the difference ranged from -0.037 to 0.025: Monte Carlo
    # error in both p-values plus the sample correlation of the columns.
    assert res.adjusted_p_value[0] == pytest.approx(sidak[0], abs=0.05)


def test_matches_gaussian_maxt_on_normal_iid_returns():
    x = returns(t=2000, n=10, rho=0.7, edge=(0.0005,), seed=7)
    boot = bootstrap_maxt_adjusted_pvalues(x, n_boot=4000)
    se = np.array([sharpe_hac_standard_error(x[:, j]) for j in range(x.shape[1])])
    t = x.mean(0) / x.std(0, ddof=1) / se
    gauss = maxt_adjusted_pvalues(t, np.corrcoef(x, rowvar=False))
    assert boot[0] == pytest.approx(gauss[0], abs=0.03)


def test_one_sided_ignores_large_negative_sharpe_ratios():
    x = returns(n=5, edge=(-0.0015, 0.0004), seed=8)
    two = bootstrap_haircut_sharpe_ratios(x, n_boot=999)
    one = bootstrap_haircut_sharpe_ratios(x, n_boot=999, two_sided=False)
    assert two.adjusted_p_value[0] < 0.05
    assert one.adjusted_p_value[0] > 0.9
    assert one.haircut_sharpe[0] == 0.0
    assert np.all(one.haircut_sharpe >= 0.0)


def test_reproducible_with_a_seed():
    x = returns(n=8, rho=0.3, seed=9)
    a = bootstrap_maxt_adjusted_pvalues(x, n_boot=299, seed=11)
    b = bootstrap_maxt_adjusted_pvalues(x, n_boot=299, seed=11)
    np.testing.assert_array_equal(a, b)


def test_explicit_block_length():
    x = returns(n=4, edge=(0.0008,), seed=10)
    for b in (1, 7, x.shape[0] // 2):
        p = bootstrap_maxt_adjusted_pvalues(x, n_boot=199, block_length=b)
        assert p.shape == (4,)


@pytest.mark.parametrize(
    ("x", "kwargs", "match"),
    [
        (np.zeros((5, 3)), {}, "at least 10 rows"),
        (np.ones((20, 2, 2)), {}, "2-D"),
        (np.full((20, 2), np.nan), {}, "NaN"),
        (np.column_stack([np.arange(20.0), np.ones(20)]), {}, r"columns \[1\]"),
        (returns(t=50, n=2), {"n_boot": 0}, "n_boot"),
        (returns(t=50, n=2), {"block_length": 0}, "block_length"),
        (returns(t=50, n=2), {"block_length": 26}, "at least two blocks"),
    ],
)
def test_validation(x, kwargs, match):
    with pytest.raises(ValueError, match=match):
        bootstrap_maxt_adjusted_pvalues(x, **kwargs)


def test_block_length_must_be_an_integer():
    with pytest.raises(TypeError):
        bootstrap_maxt_adjusted_pvalues(returns(t=50, n=2), block_length=2.5)  # type: ignore[arg-type]
