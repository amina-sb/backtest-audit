import math

import numpy as np
import pytest

from backtest_audit.haircut import maxt_adjusted_pvalues
from backtest_audit.trials import (
    correlation_factor,
    effective_number_of_trials,
    expected_max_normal,
)


def blocks(rng, t, n_blocks, size, rho):
    """``n_blocks`` independent groups of ``size`` trials, correlation ``rho`` within."""
    common = np.repeat(rng.standard_normal((t, n_blocks)), size, axis=1)
    own = rng.standard_normal((t, n_blocks * size))
    return 0.01 * (math.sqrt(rho) * common + math.sqrt(1.0 - rho) * own)


# ------------------------------------------------------------ expected maximum


@pytest.mark.parametrize(
    "n,exact",
    [
        (1, 0.0),
        (2, 1.0 / math.sqrt(math.pi)),
        (3, 3.0 / (2.0 * math.sqrt(math.pi))),
        # Tabulated values (e.g. Harter 1961)
        (5, 1.16296),
        (10, 1.53875),
        (100, 2.50759),
    ],
)
def test_expected_max_normal_known_values(n, exact):
    assert expected_max_normal(n) == pytest.approx(exact, abs=1e-5)


def test_expected_max_normal_matches_simulation():
    z = np.random.default_rng(0).standard_normal((20_000, 30)).max(axis=1)
    assert expected_max_normal(30) == pytest.approx(z.mean(), abs=4 * z.std() / math.sqrt(z.size))


def test_expected_max_normal_is_increasing_in_real_n():
    values = [expected_max_normal(n) for n in (1.0, 1.5, 2.0, 7.3, 50.0, 1e4, 1e9)]
    assert all(a < b for a, b in zip(values, values[1:], strict=False))


def test_expected_max_normal_rejects_n_below_one():
    with pytest.raises(ValueError, match="at least 1"):
        expected_max_normal(0.5)


# ----------------------------------------------------------- effective number


def test_independent_trials_count_fully():
    r = np.random.default_rng(1).normal(0.0, 0.01, size=(5_000, 40))
    res = effective_number_of_trials(r)
    assert res.n_trials == 40
    # Sample correlations of independent series are not exactly zero, which
    # costs a little; the Monte Carlo error is a fraction of a trial.
    assert res.n_effective == pytest.approx(40, rel=0.05)
    assert res.expected_max == pytest.approx(expected_max_normal(40), abs=0.03)


def test_identical_trials_count_once():
    x = np.random.default_rng(2).normal(0.0, 0.01, size=(500, 1))
    r = np.hstack([x, 2.0 * x, 0.5 * x + 0.001])  # same returns at other leverage
    res = effective_number_of_trials(r)
    assert res.n_effective == 1.0
    assert res.mean_correlation == pytest.approx(1.0)
    assert res.expected_max == pytest.approx(0.0, abs=1e-12)


def test_blocks_of_duplicates_count_as_blocks():
    rng = np.random.default_rng(3)
    base = rng.normal(0.0, 0.01, size=(2_000, 4))
    r = np.repeat(base, 25, axis=1)  # 4 independent ideas, 25 copies each
    res = effective_number_of_trials(r)
    assert res.n_effective == pytest.approx(4, rel=0.05)


def test_equicorrelated_trials_follow_the_one_factor_formula():
    # x_i = sqrt(rho) z + sqrt(1 - rho) e_i, so max_i x_i has expectation
    # sqrt(1 - rho) * E[max of N independent normals].
    rho, n = 0.5, 100
    r = blocks(np.random.default_rng(4), 20_000, 1, n, rho)
    res = effective_number_of_trials(r)
    assert res.expected_max == pytest.approx(math.sqrt(1 - rho) * expected_max_normal(n), rel=0.02)
    assert 10 < res.n_effective < 25


def test_within_block_selection_counts():
    # Two independent ideas with 50 noisy variants each are more than two
    # trials: the best variant inside a block is itself a selection.
    res = effective_number_of_trials(blocks(np.random.default_rng(5), 2_000, 2, 50, 0.9))
    assert 3 < res.n_effective < 10


def test_more_observations_than_trials_not_required():
    # T < N makes the correlation matrix singular; the factorisation copes.
    r = np.random.default_rng(6).normal(size=(30, 80))
    res = effective_number_of_trials(r)
    assert 1 <= res.n_effective <= 80


def test_result_is_reproducible_and_seeded():
    r = blocks(np.random.default_rng(7), 500, 3, 5, 0.7)
    a = effective_number_of_trials(r, seed=11)
    assert a == effective_number_of_trials(r, seed=11)
    assert a.expected_max != effective_number_of_trials(r, seed=12).expected_max


def test_monte_carlo_error_shrinks_with_draws():
    r = blocks(np.random.default_rng(8), 500, 5, 4, 0.5)
    few = effective_number_of_trials(r, n_draws=500)
    many = effective_number_of_trials(r, n_draws=20_000)
    assert many.expected_max_se < few.expected_max_se / 4
    assert few.expected_max == pytest.approx(many.expected_max, abs=4 * few.expected_max_se)


def test_dataframe_input_and_dict():
    pd = pytest.importorskip("pandas")
    r = blocks(np.random.default_rng(9), 300, 2, 3, 0.5)
    res = effective_number_of_trials(pd.DataFrame(r), n_draws=1_000)
    d = res.to_dict()
    assert d["n_trials"] == 6 and d["n_draws"] == 1_000
    assert effective_number_of_trials(r, n_draws=7).n_draws == 8
    assert "behave like" in res.summary()


@pytest.mark.parametrize(
    "bad,kwargs",
    [
        (np.zeros(10), {}),
        (np.ones((10, 1)), {}),
        (np.random.default_rng(0).normal(size=(2, 3)), {}),
        (np.full((10, 3), np.nan), {}),
        (np.hstack([np.zeros((10, 1)), np.ones((10, 2))]), {}),
        (np.random.default_rng(0).normal(size=(10, 3)), {"n_draws": 1}),
    ],
)
def test_validation(bad, kwargs):
    with pytest.raises(ValueError):
        effective_number_of_trials(bad, **kwargs)


def test_long_run_correlation_sees_lagged_copies_as_one_trial():
    rng = np.random.default_rng(21)
    e = rng.standard_normal((1_003, 10))
    lagged = np.hstack([e[3 - lag : e.shape[0] - lag] for lag in range(4)])
    per_bar = effective_number_of_trials(lagged)
    long_run = effective_number_of_trials(lagged, correlation="long_run")
    assert per_bar.n_effective > 35
    assert long_run.n_effective < 20
    assert long_run.correlation == "long_run"
    assert long_run.mean_correlation > per_bar.mean_correlation
    assert "long-run correlation" in long_run.summary()
    assert long_run.to_dict()["correlation"] == "long_run"


def test_long_run_correlation_keeps_independent_trials_nearly_independent():
    m = np.random.default_rng(22).standard_normal((2_500, 50))
    assert effective_number_of_trials(m, correlation="long_run").n_effective > 45


def test_aligned_long_run_correlation_counts_distant_copies_once():
    # 10 signals, each traded 0, 5, 10 and 15 bars late: 10 trials, not 40.
    rng = np.random.default_rng(24)
    e = rng.standard_normal((1_015, 10))
    lagged = np.hstack([e[15 - lag : e.shape[0] - lag] for lag in (0, 5, 10, 15)])
    unaligned = effective_number_of_trials(lagged, correlation="long_run")
    aligned = effective_number_of_trials(lagged, correlation="long_run", max_lag=15)
    assert unaligned.n_effective > 30
    assert aligned.n_effective < 13
    assert aligned.max_lag == 15 and unaligned.max_lag == 0
    assert "aligned up to 15 bars" in aligned.summary()
    assert aligned.to_dict()["max_lag"] == 15


def test_max_lag_needs_the_long_run_correlation():
    m = np.random.default_rng(25).standard_normal((100, 3))
    with pytest.raises(ValueError, match="long_run"):
        effective_number_of_trials(m, max_lag=3)


def test_unknown_correlation_is_an_error():
    m = np.random.default_rng(23).standard_normal((100, 3))
    with pytest.raises(ValueError, match="long_run"):
        effective_number_of_trials(m, correlation="spearman")  # type: ignore[arg-type]


def _equicorrelated(n, rho):
    return np.full((n, n), rho) + (1.0 - rho) * np.eye(n)


@pytest.mark.parametrize(("n", "rho"), [(50, 0.9), (200, 0.99), (30, 0.0)])
def test_correlation_factor_reconstructs_degenerate_spectra(n, rho):
    # n - 1 equal eigenvalues: the eigenvectors are free within that cluster.
    c = _equicorrelated(n, rho)
    f = correlation_factor(c)
    np.testing.assert_allclose(f @ f.T, c, rtol=0.0, atol=1e-10)


def test_correlation_factor_is_the_cholesky_factor_of_a_definite_matrix():
    c = _equicorrelated(50, 0.9)
    f = correlation_factor(c)
    np.testing.assert_array_equal(f, np.linalg.cholesky(c))
    assert np.all(np.triu(f, 1) == 0.0)


def test_seeded_maxt_does_not_depend_on_the_eigenbasis(monkeypatch):
    # LAPACK builds return different bases for a repeated eigenvalue (macOS
    # Accelerate vs OpenBLAS); emulate one by rotating that eigenspace.
    n = 50
    c = _equicorrelated(n, 0.9)
    t = np.zeros(n)
    t[0], t[1] = 6.0, 2.5
    before = maxt_adjusted_pvalues(t, c, step_down=True, seed=0)
    q, _ = np.linalg.qr(np.random.default_rng(1).standard_normal((n - 1, n - 1)))
    eigh = np.linalg.eigh

    def rotated(a):
        w, v = eigh(a)
        v = v.copy()
        v[:, : n - 1] = v[:, : n - 1] @ q  # the n - 1 equal eigenvalues come first
        return w, v

    monkeypatch.setattr(np.linalg, "eigh", rotated)
    np.testing.assert_array_equal(maxt_adjusted_pvalues(t, c, step_down=True, seed=0), before)


def test_correlation_factor_drops_the_null_space_of_copies():
    block = np.ones((10, 10))
    c = np.block([[block, np.zeros((10, 10))], [np.zeros((10, 10)), block]])
    f = correlation_factor(c)
    assert f.shape == (20, 2)
    np.testing.assert_allclose(f @ f.T, c, rtol=0.0, atol=1e-10)
