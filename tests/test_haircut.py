import math

import numpy as np
import pytest
from scipy.stats import norm

from backtest_audit.haircut import (
    adjust_pvalues,
    haircut_sharpe_ratios,
    maxt_adjusted_pvalues,
    sharpe_pvalues,
)

P = np.array([0.01, 0.04, 0.03, 0.005])


def test_sharpe_pvalues_two_and_one_sided():
    p2 = sharpe_pvalues([0.1, -0.1], 400)
    assert p2[0] == pytest.approx(2 * norm.sf(2.0))
    assert p2[0] == pytest.approx(p2[1])
    p1 = sharpe_pvalues([0.1, -0.1], 400, two_sided=False)
    assert p1[0] == pytest.approx(norm.sf(2.0))
    assert p1[1] == pytest.approx(norm.cdf(2.0))


def test_bonferroni_and_sidak_by_hand():
    np.testing.assert_allclose(adjust_pvalues(P, "bonferroni"), [0.04, 0.16, 0.12, 0.02])
    np.testing.assert_allclose(adjust_pvalues(P, "sidak"), 1 - (1 - P) ** 4)


def test_holm_by_hand():
    # sorted: .005 .01 .03 .04 -> 4*.005, 3*.01, 2*.03, max(1*.04, prev)
    np.testing.assert_allclose(adjust_pvalues(P, "holm"), [0.03, 0.06, 0.06, 0.02])


def test_bh_and_bhy_by_hand():
    bh = np.array([0.02, 0.04, 0.04, 0.02])
    np.testing.assert_allclose(adjust_pvalues(P, "bh"), bh)
    c4 = 1 + 1 / 2 + 1 / 3 + 1 / 4
    np.testing.assert_allclose(adjust_pvalues(P, "bhy"), bh * c4)


def test_method_strictness_ordering():
    rng = np.random.default_rng(0)
    p = rng.uniform(0, 0.2, size=50)
    bonf, holm = adjust_pvalues(p, "bonferroni"), adjust_pvalues(p, "holm")
    sidak, bh = adjust_pvalues(p, "sidak"), adjust_pvalues(p, "bh")
    bhy = adjust_pvalues(p, "bhy")
    assert np.all(holm <= bonf + 1e-15)
    assert np.all(sidak <= bonf + 1e-15)
    assert np.all(bh <= bhy + 1e-15)
    for adj in (bonf, holm, sidak, bh, bhy):
        assert np.all(adj >= p - 1e-15)
        assert np.all(adj <= 1.0)


@pytest.mark.parametrize("method", ["bonferroni", "sidak", "holm", "bh", "bhy"])
def test_single_test_needs_no_adjustment(method):
    np.testing.assert_allclose(adjust_pvalues([0.03], method), [0.03])
    res = haircut_sharpe_ratios([0.08], 500, method=method)
    assert res.haircut_sharpe[0] == pytest.approx(0.08)
    assert res.haircut[0] == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize("method", ["holm", "bh", "bhy"])
def test_n_tests_pads_with_uninformative_tests(method):
    p = np.array([0.001, 0.02, 0.2])
    padded = adjust_pvalues(np.concatenate([p, np.ones(7)]), method)[:3]
    np.testing.assert_allclose(adjust_pvalues(p, method, n_tests=10), padded)


def test_bonferroni_haircut_closed_form():
    sr, t, m = 0.12, 1_000, 20
    res = haircut_sharpe_ratios([sr], t, method="bonferroni", n_tests=m)
    p = 2 * norm.sf(sr * math.sqrt(t))
    expected = norm.isf(min(m * p, 1.0) / 2) / math.sqrt(t)
    assert res.haircut_sharpe[0] == pytest.approx(expected)
    assert 0 < res.haircut[0] < 1


def test_haircut_grows_with_number_of_tests():
    cuts = [
        haircut_sharpe_ratios([0.1], 1_000, method="bonferroni", n_tests=m).haircut[0]
        for m in (1, 10, 100, 1_000)
    ]
    assert cuts == sorted(cuts)
    assert cuts[0] == pytest.approx(0.0, abs=1e-12)


def test_weak_sharpe_is_cut_to_zero_and_signs_are_kept():
    res = haircut_sharpe_ratios([0.02, -0.15, 0.15], 500, method="bhy", n_tests=100)
    assert res.haircut_sharpe[0] == pytest.approx(0.0, abs=1e-12)  # adjusted p hits 1
    assert res.haircut_sharpe[1] < 0
    assert res.haircut_sharpe[1] == pytest.approx(-res.haircut_sharpe[2])
    assert np.all(np.abs(res.haircut_sharpe) <= np.abs(res.sharpe))


def test_one_sided_negative_sharpe_haircut_is_zero():
    res = haircut_sharpe_ratios([-0.1, 0.1], 400, method="holm", two_sided=False)
    assert res.haircut_sharpe[0] == 0.0
    assert 0 < res.haircut_sharpe[1] < 0.1


def test_haircut_end_to_end_on_trial_matrix():
    rng = np.random.default_rng(9)
    trials = rng.normal(0, 0.01, size=(1_260, 100))
    trials[:, 0] += 0.0015  # one genuine strategy (daily SR ~ 0.15)
    sharpes = trials.mean(0) / trials.std(0, ddof=1)
    res = haircut_sharpe_ratios(sharpes, trials.shape[0], method="bhy")
    survivors = np.flatnonzero(res.adjusted_p_value < 0.05)
    assert survivors.tolist() == [0]
    assert res.haircut[0] < 0.5


@pytest.mark.parametrize(
    "kwargs,match",
    [
        ({"pvalues": [0.1, 1.2]}, r"\[0, 1\]"),
        ({"pvalues": []}, "non-empty"),
        ({"pvalues": [0.1], "method": "fdr"}, "unknown method"),
        ({"pvalues": [0.1, 0.2], "n_tests": 1}, "cannot be smaller"),
    ],
)
def test_adjust_validation(kwargs, match):
    with pytest.raises(ValueError, match=match):
        adjust_pvalues(**kwargs)


def test_sharpe_pvalue_validation():
    with pytest.raises(ValueError):
        sharpe_pvalues([0.1], 1)
    with pytest.raises(ValueError):
        sharpe_pvalues([np.nan], 100)


def test_standard_errors_replace_the_iid_error():
    sr = np.array([0.1, -0.05, 0.02])
    iid = haircut_sharpe_ratios(sr, 400, method="holm")
    same = haircut_sharpe_ratios(sr, 400, method="holm", standard_errors=1 / 20)
    np.testing.assert_allclose(same.adjusted_p_value, iid.adjusted_p_value, rtol=1e-12)
    np.testing.assert_allclose(same.haircut_sharpe, iid.haircut_sharpe, rtol=1e-12)
    # Doubling every error is the same as a quarter of the observations.
    wide = haircut_sharpe_ratios(sr, 400, method="holm", standard_errors=[0.1, 0.1, 0.1])
    short = haircut_sharpe_ratios(sr, 100, method="holm")
    np.testing.assert_allclose(wide.adjusted_p_value, short.adjusted_p_value, rtol=1e-12)
    np.testing.assert_allclose(wide.haircut_sharpe, short.haircut_sharpe, rtol=1e-12)


def test_per_strategy_standard_errors():
    p = sharpe_pvalues([0.1, 0.1], 400, standard_errors=[0.05, 0.1])
    assert p[0] == pytest.approx(2 * norm.sf(2.0))
    assert p[1] == pytest.approx(2 * norm.sf(1.0))
    res = haircut_sharpe_ratios([0.1, 0.1], 400, method="bonferroni", standard_errors=[0.05, 0.1])
    assert res.haircut_sharpe[0] == pytest.approx(norm.isf(2 * norm.sf(2.0)) * 0.05)
    assert res.haircut_sharpe[1] == pytest.approx(norm.isf(2 * norm.sf(1.0)) * 0.1)


@pytest.mark.parametrize("se", [0.0, -0.1, np.inf, np.nan, [0.1, 0.1]])
def test_standard_errors_validation(se):
    with pytest.raises(ValueError):
        sharpe_pvalues([0.1, 0.2, 0.3], 100, standard_errors=se)


def _equicorrelated(n, rho):
    c = np.full((n, n), rho)
    np.fill_diagonal(c, 1.0)
    return c


def _one_factor_maxt(c, n, rho):
    """Exact P(max |Z_j| >= c) for n equicorrelated standard normals."""
    from scipy.integrate import quad

    a, b = math.sqrt(rho), math.sqrt(1.0 - rho)

    def integrand(x):
        inside = norm.cdf((c - a * x) / b) - norm.cdf((-c - a * x) / b)
        return norm.pdf(x) * -math.expm1(n * math.log(inside)) if inside > 0 else norm.pdf(x)

    return quad(integrand, -12, 12, limit=400, points=[0.0])[0]


def test_maxt_with_independent_tests_is_sidak():
    t = np.linspace(0.0, 5.0, 30)
    adj = maxt_adjusted_pvalues(t, np.eye(30))
    np.testing.assert_allclose(adj, adjust_pvalues(2 * norm.sf(t), "sidak"), rtol=0.03)


def test_maxt_with_copies_needs_no_adjustment():
    t = np.linspace(0.5, 5.0, 20)
    adj = maxt_adjusted_pvalues(t, np.ones((20, 20)))
    np.testing.assert_allclose(adj, 2 * norm.sf(t), rtol=0.03)


# The importance-sampling estimates below have a Monte Carlo spread of about
# 1.2% per seed at 20,000 draws; averaging four seeds puts the 3% tolerance at
# about five standard deviations instead of two and a half.
_SEEDS = range(4)


@pytest.mark.parametrize("c", [1.0, 2.5, 3.5, 4.5, 5.5])
def test_maxt_matches_the_one_factor_closed_form(c):
    n, rho = 50, 0.9
    t = np.zeros(n)
    t[0] = c
    corr = _equicorrelated(n, rho)
    adj = np.mean([maxt_adjusted_pvalues(t, corr, n_draws=20_000, seed=s)[0] for s in _SEEDS])
    assert adj == pytest.approx(_one_factor_maxt(c, n, rho), rel=0.03)


def test_maxt_one_sided_independent_is_sidak():
    t = np.array([-1.0, 0.5, 2.0, 3.0, 4.0])
    adj = maxt_adjusted_pvalues(t, np.eye(5), two_sided=False, n_draws=40_000)
    np.testing.assert_allclose(adj, 1 - (1 - norm.sf(t)) ** 5, rtol=0.03)


def test_maxt_stays_within_the_exact_bounds_and_is_monotone():
    rng = np.random.default_rng(3)
    x = rng.standard_normal((500, 40)) @ rng.standard_normal((40, 40))
    corr = np.corrcoef(x, rowvar=False)
    t = rng.normal(0.0, 2.0, size=40)
    adj = maxt_adjusted_pvalues(t, corr)
    p = 2 * norm.sf(np.abs(t))
    assert np.all(adj >= p)
    assert np.all(adj <= adjust_pvalues(p, "sidak") + 1e-15)
    order = np.argsort(np.abs(t))
    assert np.all(np.diff(adj[order]) <= 1e-12)


def test_maxt_is_reproducible_with_a_seed():
    t = np.array([1.0, 2.0, 3.5, 4.5])
    corr = _equicorrelated(4, 0.5)
    a = maxt_adjusted_pvalues(t, corr, seed=7)
    np.testing.assert_array_equal(a, maxt_adjusted_pvalues(t, corr, seed=7))
    assert not np.array_equal(a, maxt_adjusted_pvalues(t, corr, seed=8))


def test_maxt_single_test_and_huge_statistics():
    np.testing.assert_allclose(maxt_adjusted_pvalues([2.0], [[1.0]]), [2 * norm.sf(2.0)])
    adj = maxt_adjusted_pvalues([50.0, 1.0], np.eye(2))
    assert adj[0] == 0.0
    assert 0 < adj[1] < 1


def _holm_sidak(p):
    order = np.argsort(p, kind="stable")
    out = np.empty(p.size)
    out[order] = np.maximum.accumulate(1 - (1 - p[order]) ** (p.size - np.arange(p.size)))
    return out


def test_stepdown_maxt_with_independent_tests_is_holm_sidak():
    t = np.linspace(0.0, 5.0, 30)
    adj = maxt_adjusted_pvalues(t, np.eye(30), step_down=True)
    np.testing.assert_allclose(adj, _holm_sidak(2 * norm.sf(t)), rtol=0.03)


def test_stepdown_maxt_one_sided_independent():
    t = np.array([-1.0, 0.5, 2.0, 3.0, 4.0])
    adj = maxt_adjusted_pvalues(t, np.eye(5), two_sided=False, step_down=True, n_draws=40_000)
    expected = np.maximum.accumulate(1 - (1 - norm.sf(t[::-1])) ** np.arange(5, 0, -1))[::-1]
    np.testing.assert_allclose(adj, expected, rtol=0.03)


def test_stepdown_maxt_drops_a_group_once_it_is_rejected():
    # Two unrelated signals, 25 exact copies each. Once the strong one is
    # rejected, the weak one competes only with its own copies: raw p-value.
    corr = np.zeros((50, 50))
    corr[:25, :25] = corr[25:, 25:] = 1.0
    t = np.r_[np.full(25, 5.0), np.full(25, 2.2)]
    p = 2 * norm.sf(2.2)
    single = maxt_adjusted_pvalues(t, corr)
    step = maxt_adjusted_pvalues(t, corr, step_down=True)
    np.testing.assert_allclose(single[25:], 1 - (1 - p) ** 2, rtol=0.03)
    np.testing.assert_allclose(step[25:], p, rtol=1e-12)
    np.testing.assert_allclose(step[:25], single[:25], rtol=0.03)
    assert np.all(step[25:] < 0.05) and np.all(single[25:] > 0.05)


@pytest.mark.parametrize("c2", [2.0, 3.0, 4.5])
def test_stepdown_maxt_matches_the_one_factor_closed_form_on_the_subset(c2):
    n, rho = 50, 0.9
    t = np.zeros(n)
    t[0], t[1] = 6.0, c2
    corr = _equicorrelated(n, rho)
    adj = np.mean(
        [maxt_adjusted_pvalues(t, corr, step_down=True, n_draws=20_000, seed=s)[1] for s in _SEEDS]
    )
    assert adj == pytest.approx(_one_factor_maxt(c2, n - 1, rho), rel=0.03)


def test_stepdown_maxt_bounds_and_ordering():
    rng = np.random.default_rng(3)
    x = rng.standard_normal((500, 40)) @ rng.standard_normal((40, 40))
    corr = np.corrcoef(x, rowvar=False)
    t = rng.normal(0.0, 2.0, size=40)
    p = 2 * norm.sf(np.abs(t))
    single = maxt_adjusted_pvalues(t, corr)
    step = maxt_adjusted_pvalues(t, corr, step_down=True)
    assert np.all(step >= p)
    assert np.all(step <= _holm_sidak(p) + 1e-15)
    order = np.argsort(np.abs(t))
    assert np.all(np.diff(step[order]) <= 0)
    best = int(np.argmax(np.abs(t)))
    assert step[best] == pytest.approx(single[best], rel=0.03)
    # Never stricter than single-step, up to the Monte Carlo error of both.
    assert np.all(step <= single * 1.03)


def test_stepdown_maxt_ties_share_one_adjusted_pvalue():
    t = np.array([3.0, 1.0, 3.0, 2.0, 2.0])
    adj = maxt_adjusted_pvalues(t, _equicorrelated(5, 0.3), step_down=True)
    assert adj[0] == adj[2] and adj[3] == adj[4]
    assert adj[0] < adj[3] < adj[1]


def test_stepdown_maxt_single_test():
    adj = maxt_adjusted_pvalues([2.0], [[1.0]], step_down=True)
    np.testing.assert_allclose(adj, [2 * norm.sf(2.0)])


@pytest.mark.parametrize(
    "corr,match",
    [
        (np.eye(2), r"\(3, 3\)"),
        ([[1, 0.5, 0], [0.4, 1, 0], [0, 0, 1]], "symmetric"),
        ([[2, 0, 0], [0, 1, 0], [0, 0, 1]], "unit diagonal"),
        ([[1, 0.9, -0.9], [0.9, 1, 0.9], [-0.9, 0.9, 1]], "semi-definite"),
        ([[1, np.nan, 0], [np.nan, 1, 0], [0, 0, 1]], "NaN"),
    ],
)
def test_maxt_correlation_validation(corr, match):
    with pytest.raises(ValueError, match=match):
        maxt_adjusted_pvalues([1.0, 2.0, 3.0], corr)


def test_maxt_haircut_is_milder_than_bonferroni_for_correlated_variants():
    rng = np.random.default_rng(11)
    common = rng.normal(0, 0.01, size=(1_260, 1))
    trials = 0.95 * common + math.sqrt(1 - 0.95**2) * rng.normal(0, 0.01, size=(1_260, 60))
    trials += 0.0012  # every variant carries the same edge
    sharpes = trials.mean(0) / trials.std(0, ddof=1)
    corr = np.corrcoef(trials, rowvar=False)
    maxt = haircut_sharpe_ratios(sharpes, 1_260, method="maxt", correlation=corr)
    bonf = haircut_sharpe_ratios(sharpes, 1_260, method="bonferroni")
    best = int(np.argmax(sharpes))
    assert maxt.adjusted_p_value[best] < bonf.adjusted_p_value[best]
    assert maxt.haircut[best] < bonf.haircut[best]
    assert np.all(maxt.adjusted_p_value >= maxt.p_value)
    assert maxt.method == "maxt" and maxt.n_tests == 60


def test_stepdown_haircut_keeps_the_best_and_relaxes_the_runner_ups():
    rng = np.random.default_rng(5)
    t_obs = 1_260
    a = rng.normal(0, 0.01, size=(t_obs, 1))
    b = rng.normal(0, 0.01, size=(t_obs, 1))
    own = rng.normal(0, 0.01, size=(t_obs, 40))
    trials = np.hstack([0.95 * a + 0.31 * own[:, :20], 0.95 * b + 0.31 * own[:, 20:]])
    trials[:, :20] += 0.0015  # signal a is real, signal b is weaker
    trials[:, 20:] += 0.0007
    sharpes = trials.mean(0) / trials.std(0, ddof=1)
    corr = np.corrcoef(trials, rowvar=False)
    single = haircut_sharpe_ratios(sharpes, t_obs, method="maxt", correlation=corr)
    step = haircut_sharpe_ratios(sharpes, t_obs, method="maxt_stepdown", correlation=corr)
    best = int(np.argmax(sharpes))
    assert step.adjusted_p_value[best] == pytest.approx(single.adjusted_p_value[best], rel=0.03)
    assert np.all(step.adjusted_p_value[20:] < single.adjusted_p_value[20:])
    assert np.all(np.abs(step.haircut_sharpe) <= np.abs(sharpes))
    assert step.method == "maxt_stepdown" and step.n_tests == 40


def test_maxt_haircut_validation():
    with pytest.raises(ValueError, match="needs the correlation"):
        haircut_sharpe_ratios([0.1, 0.2], 500, method="maxt")
    with pytest.raises(ValueError, match="every tested strategy"):
        haircut_sharpe_ratios([0.1, 0.2], 500, method="maxt", correlation=np.eye(2), n_tests=5)
    with pytest.raises(ValueError, match="only used by"):
        haircut_sharpe_ratios([0.1, 0.2], 500, method="holm", correlation=np.eye(2))
    with pytest.raises(ValueError, match="needs the correlation"):
        haircut_sharpe_ratios([0.1, 0.2], 500, method="maxt_stepdown")
    for method in ("maxt", "maxt_stepdown"):
        with pytest.raises(ValueError, match="maxt_adjusted_pvalues"):
            adjust_pvalues([0.1, 0.2], method)
