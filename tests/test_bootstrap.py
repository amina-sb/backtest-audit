import math

import numpy as np
import pytest
from scipy import linalg, signal
from scipy.stats import norm

from backtest_audit.bootstrap import (
    _ar_pseudo_world,
    _ar_variance_ratio,
    _root_modulus,
    _simulate_ar,
    _studentized_quantile,
    calibrated_block_length,
    circular_block_bootstrap_indices,
    optimal_block_length,
    sharpe_confidence_interval,
    stationary_bootstrap_indices,
)
from backtest_audit.hac import _sharpe_influence, sharpe_hac_standard_error
from backtest_audit.stats import sharpe_ratio


def _ar1(phi: float, n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    e = rng.standard_normal(n + 200)
    x = np.empty_like(e)
    x[0] = e[0]
    for t in range(1, e.size):
        x[t] = phi * x[t - 1] + e[t]
    return x[200:]


def _ar2(a1: float, a2: float, n: int, seed: int) -> np.ndarray:
    e = np.random.default_rng(seed).standard_normal(n + 200)
    return signal.lfilter([1.0], [1.0, -a1, -a2], e)[200:]


def _logistic_ar1(phi: float, n: int) -> np.ndarray:
    """AR(1) driven by the chaotic logistic map: deterministic, no RNG involved."""
    z, prev, out = 0.3, 0.0, []
    for _ in range(n):
        z = 3.99 * z * (1.0 - z)
        prev = phi * prev + (z - 0.5)
        out.append(prev)
    return np.array(out)


# ---------------------------------------------------------------- block length


@pytest.mark.parametrize(
    ("phi", "n", "expected"),
    [
        (0.0, 1500, 3.0375955636883396),
        (0.4, 1500, 13.931302960699055),
        (0.7, 1500, 24.197692431678945),
        (-0.4, 1500, 26.236631702381192),
        # No run of five insignificant autocorrelations within the search range.
        (0.98, 150, 18.42282001419968),
    ],
)
def test_block_length_matches_reference_values(phi, n, expected):
    # Reference values from the `arch` package's optimal_block_length
    # ("stationary" column), an independent implementation of the same method.
    assert optimal_block_length(_logistic_ar1(phi, n)) == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize(
    ("phi", "n", "expected"),
    [
        (0.0, 1500, 3.477178904870861),
        (0.4, 1500, 15.94736091643761),
        (0.7, 1500, 27.69944316346786),
        (-0.4, 1500, 30.033445986342034),
        (0.98, 150, 21.088864458250953),
    ],
)
def test_circular_block_length_matches_reference_values(phi, n, expected):
    # The `arch` package's "circular" column for the same series.
    got = optimal_block_length(_logistic_ar1(phi, n), kind="circular")
    assert got == pytest.approx(expected, rel=1e-12)


def test_circular_block_length_is_clipped_like_the_stationary_one():
    n = 2000
    x = np.diff(_ar1(0.0, n + 1, seed=0))
    assert optimal_block_length(x, kind="circular") == math.ceil(3 * math.sqrt(n))


def test_block_length_rejects_an_unknown_kind():
    with pytest.raises(ValueError, match="kind"):
        optimal_block_length(_ar1(0.0, 100, seed=0), kind="moving")


@pytest.mark.parametrize("phi", [0.2, 0.5, 0.8])
def test_block_length_is_close_to_the_ar1_optimum(phi):
    # For AR(1), G / sum R(k) = 2 phi / (1 - phi^2), so b* = (2 phi / (1 - phi^2))^(2/3) n^(1/3).
    n = 5000
    theory = (2 * phi / (1 - phi**2)) ** (2 / 3) * n ** (1 / 3)
    estimates = [optimal_block_length(_ar1(phi, n, seed)) for seed in range(20)]
    assert np.median(estimates) == pytest.approx(theory, rel=0.15)


def test_block_length_grows_with_persistence():
    lengths = [optimal_block_length(_ar1(phi, 2000, seed=3)) for phi in (0.0, 0.3, 0.6, 0.9)]
    assert lengths == sorted(lengths)
    assert lengths[0] < 3.0


def test_block_length_is_at_least_one():
    assert min(optimal_block_length(_ar1(0.0, 300, seed)) for seed in range(20)) >= 1.0


def test_over_differenced_series_get_the_longest_blocks():
    # The spectral density of diff(white noise) is zero at frequency zero, so the
    # optimal block length diverges and is clipped to ceil(min(3 sqrt(n), n / 3)).
    n = 2000
    x = np.diff(_ar1(0.0, n + 1, seed=0))
    assert optimal_block_length(x) == math.ceil(3 * math.sqrt(n))


def test_block_length_rejects_bad_input():
    with pytest.raises(ValueError, match="constant"):
        optimal_block_length(np.full(50, 0.01))
    with pytest.raises(ValueError, match="at least 10"):
        optimal_block_length(np.ones(5))
    with pytest.raises(ValueError, match="NaN"):
        optimal_block_length([0.1, np.nan] * 10)


# ---------------------------------------------------------------- resampling


def _block_lengths(row: np.ndarray, n: int) -> list[int]:
    """Lengths of the runs in which each index follows the previous one (mod n)."""
    breaks = np.flatnonzero(row[1:] != (row[:-1] + 1) % n) + 1
    return np.diff(np.concatenate([[0], breaks, [row.size]])).tolist()


def test_resamples_have_the_requested_shape_and_range():
    idx = stationary_bootstrap_indices(50, 4.0, 30, seed=0)
    assert idx.shape == (30, 50)
    assert idx.min() >= 0 and idx.max() < 50


def test_mean_block_length_matches():
    n, b = 1000, 8.0
    idx = stationary_bootstrap_indices(n, b, 200, seed=1)
    # Blocks cut by the end of a resample are shorter, so look only at
    # blocks that ended inside it.
    lengths = [length for row in idx for length in _block_lengths(row, n)[:-1]]
    # A new start can coincide with the continuation of the previous block
    # (probability 1/n), which merges two blocks; negligible at n = 1000.
    assert np.mean(lengths) == pytest.approx(b, rel=0.03)


def test_block_length_one_is_the_iid_bootstrap():
    idx = stationary_bootstrap_indices(200, 1.0, 500, seed=2)
    counts = np.bincount(idx.ravel(), minlength=200)
    # Every bar is drawn independently and uniformly: 500 draws per bar on average.
    assert counts.min() > 400 and counts.max() < 600
    first_lag = np.mean(idx[:, 1:] == (idx[:, :-1] + 1) % 200)
    assert first_lag == pytest.approx(1 / 200, abs=0.002)


def test_very_long_blocks_give_circular_shifts():
    n = 100
    idx = stationary_bootstrap_indices(n, 1e12, 20, seed=3)
    np.testing.assert_array_equal(idx, (idx[:, :1] + np.arange(n)) % n)


def test_resampling_is_reproducible():
    a = stationary_bootstrap_indices(64, 5.0, 10, seed=42)
    b = stationary_bootstrap_indices(64, 5.0, 10, seed=np.random.default_rng(42))
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, stationary_bootstrap_indices(64, 5.0, 10, seed=43))


@pytest.mark.parametrize(
    ("args", "match"),
    [((0, 2.0, 10), "positive"), ((10, 2.0, 0), "positive"), ((10, 0.5, 5), ">= 1")],
)
def test_resampling_rejects_bad_arguments(args, match):
    with pytest.raises(ValueError, match=match):
        stationary_bootstrap_indices(*args)


def test_resampling_rejects_infinite_block_length():
    with pytest.raises(ValueError, match="finite"):
        stationary_bootstrap_indices(10, math.inf, 5)


def test_circular_resamples_are_whole_wrapped_blocks():
    n, b = 23, 5
    idx = circular_block_bootstrap_indices(n, b, 40, seed=0)
    assert idx.shape == (40, 25)
    blocks = idx.reshape(40, 5, b)
    np.testing.assert_array_equal(blocks, (blocks[:, :, :1] + np.arange(b)) % n)


def test_circular_resamples_draw_every_bar_equally_often():
    n, b = 30, 7
    idx = circular_block_bootstrap_indices(n, b, 6000, seed=1)
    counts = np.bincount(idx.ravel(), minlength=n)
    expected = idx.size / n
    assert np.abs(counts / expected - 1).max() < 0.03


def test_circular_block_length_one_is_the_iid_bootstrap():
    idx = circular_block_bootstrap_indices(200, 1, 300, seed=2)
    assert idx.shape == (300, 200)
    first_lag = np.mean(idx[:, 1:] == (idx[:, :-1] + 1) % 200)
    assert first_lag == pytest.approx(1 / 200, abs=0.002)


def test_circular_resampling_is_reproducible():
    a = circular_block_bootstrap_indices(64, 4, 10, seed=42)
    b = circular_block_bootstrap_indices(64, 4, 10, seed=np.random.default_rng(42))
    np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize(
    ("args", "error", "match"),
    [
        ((0, 2, 10), ValueError, "positive"),
        ((10, 2, 0), ValueError, "positive"),
        ((10, 0, 5), ValueError, r"\[1, n_obs\]"),
        ((10, 11, 5), ValueError, r"\[1, n_obs\]"),
        ((10, 2.5, 5), TypeError, "integer"),
        ((10, True, 5), TypeError, "integer"),
    ],
)
def test_circular_resampling_rejects_bad_arguments(args, error, match):
    with pytest.raises(error, match=match):
        circular_block_bootstrap_indices(*args)


# ---------------------------------------------------------------- Sharpe interval


def test_iid_returns_match_the_closed_form_standard_error():
    x = 0.05 + np.random.default_rng(4).standard_normal(3000)
    res = sharpe_confidence_interval(x, n_boot=2000, seed=0)
    assert res.sharpe == pytest.approx(sharpe_ratio(x))
    assert res.lower < res.sharpe < res.upper
    assert res.block_length < 2.0
    assert res.standard_error_ratio == pytest.approx(1.0, abs=0.08)


def test_autocorrelation_widens_the_interval():
    # For Gaussian AR(1) with a small Sharpe ratio, the variance of the sample
    # Sharpe ratio is (1 + phi) / (1 - phi) times the i.i.d. one: ratio 2 at 0.6.
    ratios = [
        sharpe_confidence_interval(
            _ar1(0.6, 4000, seed), n_boot=1000, seed=seed
        ).standard_error_ratio
        for seed in range(5)
    ]
    assert np.median(ratios) == pytest.approx(2.0, rel=0.15)


def test_block_length_one_ignores_autocorrelation():
    x = _ar1(0.6, 4000, seed=0)
    res = sharpe_confidence_interval(x, n_boot=1000, block_length=1.0, seed=0)
    assert res.block_length == 1.0
    assert res.standard_error_ratio == pytest.approx(1.0, abs=0.1)


def test_interval_covers_the_true_sharpe_ratio_under_autocorrelation():
    phi, true_sr, n, reps = 0.5, 0.1, 500, 200
    shift = true_sr / np.sqrt(1 - phi**2)  # AR(1) innovations have unit variance
    z = norm.ppf(0.975)
    covered = covered_iid = 0
    for seed in range(reps):
        res = sharpe_confidence_interval(shift + _ar1(phi, n, seed), n_boot=500, seed=seed)
        covered += res.lower <= true_sr <= res.upper
        covered_iid += abs(res.sharpe - true_sr) <= z * res.iid_standard_error
    # The i.i.d. interval covers about 3 times in 4; the bootstrap close to 95%.
    assert covered / reps >= 0.87
    assert covered_iid / reps <= 0.80


def test_interval_is_reproducible():
    x = _ar1(0.3, 300, seed=5)
    a = sharpe_confidence_interval(x, n_boot=300, seed=9)
    assert a == sharpe_confidence_interval(x, n_boot=300, seed=9)
    assert a != sharpe_confidence_interval(x, n_boot=300, seed=10)


def test_risk_free_rate_and_confidence_are_applied():
    x = 0.01 + 0.02 * np.random.default_rng(6).standard_normal(500)
    res = sharpe_confidence_interval(x, risk_free=0.01, confidence=0.5, n_boot=500, seed=0)
    wide = sharpe_confidence_interval(x, risk_free=0.01, confidence=0.99, n_boot=500, seed=0)
    assert res.sharpe == pytest.approx(sharpe_ratio(x, risk_free=0.01))
    assert wide.lower < res.lower < res.upper < wide.upper


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [({"confidence": 1.0}, "confidence"), ({"n_boot": 1}, "n_boot")],
)
def test_interval_rejects_bad_arguments(kwargs, match):
    with pytest.raises(ValueError, match=match):
        sharpe_confidence_interval(_ar1(0.0, 100, seed=0), **kwargs)


def test_flat_resample_is_an_error():
    x = np.zeros(10)
    x[0] = 0.01
    with pytest.raises(ValueError, match="zero variance"):
        sharpe_confidence_interval(x, block_length=1.0, n_boot=200, seed=0)


# ---------------------------------------------------------------- studentized interval


def test_studentized_interval_is_symmetric_around_the_sharpe_ratio():
    x = 0.05 + _ar1(0.3, 400, seed=7)
    res = sharpe_confidence_interval(x, n_boot=500, method="studentized", seed=0)
    assert res.method == "studentized"
    assert res.sharpe == pytest.approx(sharpe_ratio(x))
    assert (res.lower + res.upper) / 2 == pytest.approx(res.sharpe, abs=1e-15)
    assert res.standard_error == pytest.approx(sharpe_hac_standard_error(x))
    assert float(res.block_length).is_integer()


def test_studentized_interval_on_iid_returns_is_close_to_normal():
    x = 0.05 + np.random.default_rng(8).standard_normal(3000)
    res = sharpe_confidence_interval(x, n_boot=2000, method="studentized", seed=0)
    # The Politis-White rule gives white noise blocks of up to about 3 bars.
    assert res.block_length <= 4.0
    assert res.standard_error_ratio == pytest.approx(1.0, abs=0.08)
    half_width = (res.upper - res.lower) / 2
    assert half_width / res.standard_error == pytest.approx(norm.ppf(0.975), rel=0.08)


def test_studentized_standard_error_sees_autocorrelation():
    ratios = [
        sharpe_confidence_interval(
            _ar1(0.6, 4000, seed), n_boot=200, method="studentized", seed=seed
        ).standard_error_ratio
        for seed in range(5)
    ]
    assert np.median(ratios) == pytest.approx(2.0, rel=0.15)


def test_studentized_interval_covers_better_on_short_persistent_series():
    # 120 bars of AR(1) with phi = 0.5. In this setting the percentile interval
    # covered 86.5% and the studentized one 93% (docs/design.md, section 2).
    phi, true_sr, n, reps = 0.5, 0.1, 120, 200
    shift = true_sr / np.sqrt(1 - phi**2)
    covered = {"percentile": 0, "studentized": 0}
    for seed in range(reps):
        x = shift + _ar1(phi, n, seed)
        for method in covered:
            res = sharpe_confidence_interval(x, n_boot=299, method=method, seed=seed)
            covered[method] += res.lower <= true_sr <= res.upper
    assert covered["studentized"] / reps >= 0.92
    assert covered["studentized"] - covered["percentile"] >= 0.04 * reps


def test_studentized_block_length_is_rounded():
    x = _ar1(0.3, 50, seed=9)
    res = sharpe_confidence_interval(x, n_boot=50, block_length=3.6, method="studentized", seed=0)
    assert res.block_length == 4.0
    res = sharpe_confidence_interval(x, n_boot=50, block_length=49, method="studentized", seed=0)
    assert res.block_length == 49.0
    assert np.isfinite(res.lower) and np.isfinite(res.upper)


@pytest.mark.parametrize("block_length", [49.6, 50, 80])
def test_studentized_interval_rejects_a_block_as_long_as_the_series(block_length):
    # One block holding every bar resamples only rotations of the series; the
    # interval was a ratio of round-off errors and changed with the seed.
    x = _ar1(0.3, 50, seed=9)
    with pytest.raises(ValueError, match="shorter than the series"):
        sharpe_confidence_interval(
            x, n_boot=50, block_length=block_length, method="studentized", seed=0
        )


def _reference_abs_t(x, sharpe, n_boot, b, seed):
    """|t*| from explicit resamples, as the interval computed them before block sums."""
    n_blocks = -(-x.size // b)
    sample = x[circular_block_bootstrap_indices(x.size, b, n_boot, seed=seed)]
    boot = sample.mean(axis=1) / sample.std(axis=1, ddof=1)
    z = _sharpe_influence(sample).reshape(n_boot, n_blocks, b).sum(axis=2)
    se = np.sqrt((z**2).mean(axis=1) / b / sample.shape[1])
    return np.abs((boot - sharpe) / se)


@pytest.mark.parametrize(
    ("shift", "n", "b"),
    [(0.05, 250, 1), (0.05, 250, 7), (0.05, 251, 20), (0.0, 1000, 33), (3.0, 300, 5)],
)
def test_studentized_quantile_from_block_sums_matches_explicit_resamples(shift, n, b):
    # shift = 3 puts the mean far from zero relative to the noise, where
    # moments from uncentered sums would cancel.
    x = shift + _ar1(0.4, n, seed=16)
    sharpe = sharpe_ratio(x)
    expected = np.quantile(_reference_abs_t(x, sharpe, 400, b, seed=2), 0.9)
    got = _studentized_quantile(x, sharpe, 0.9, 400, b, np.random.default_rng(2))
    assert got == pytest.approx(expected, rel=1e-9)


@pytest.mark.filterwarnings("error")
def test_resamples_of_one_repeated_block_widen_the_interval():
    # Two blocks of 6 on 12 bars: one resample in 12 repeats a single block,
    # whose influence sums are exactly zero.
    x = 0.1 + _ar1(0.2, 12, seed=17)
    sharpe = sharpe_ratio(x)
    q = _studentized_quantile(x, sharpe, 0.95, 400, 6, np.random.default_rng(0))
    assert q == math.inf
    q = _studentized_quantile(x, sharpe, 0.5, 400, 6, np.random.default_rng(0))
    assert math.isfinite(q)


@pytest.mark.parametrize("method", ["percentile", "studentized"])
def test_interval_records_how_the_block_length_was_chosen(method):
    x = _ar1(0.3, 200, seed=18)
    plug = sharpe_confidence_interval(x, n_boot=50, method=method, seed=0)
    given = sharpe_confidence_interval(x, n_boot=50, method=method, block_length=3, seed=0)
    assert (plug.block_length_choice, given.block_length_choice) == ("plug_in", "given")
    assert plug.label == given.label == method


def test_studentized_interval_is_reproducible():
    x = _ar1(0.3, 300, seed=5)
    a = sharpe_confidence_interval(x, n_boot=300, method="studentized", seed=9)
    assert a == sharpe_confidence_interval(x, n_boot=300, method="studentized", seed=9)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"method": "bca"}, "method"),
        ({"method": "studentized", "block_length": 0.5}, "block_length"),
        ({"method": "studentized", "block_length": math.inf}, "block_length"),
    ],
)
def test_studentized_interval_rejects_bad_arguments(kwargs, match):
    with pytest.raises(ValueError, match=match):
        sharpe_confidence_interval(_ar1(0.0, 100, seed=0), **kwargs)


def test_studentized_flat_resample_is_an_error():
    x = np.zeros(10)
    x[0] = 0.01
    with pytest.raises(ValueError, match="zero variance"):
        sharpe_confidence_interval(x, block_length=1, n_boot=200, method="studentized", seed=0)


# ---------------------------------------------------------------- calibrated block length


def test_pseudo_world_of_order_one_is_the_yule_walker_ar1():
    x = 0.02 + _logistic_ar1(0.6, 500)
    a, resid, true_sharpe = _ar_pseudo_world(x, 1)
    d = x - x.mean()
    phi = (d[1:] @ d[:-1]) / (d @ d)
    assert a.shape == (1,)
    assert a[0] == pytest.approx(phi, rel=1e-12)
    assert resid.mean() == pytest.approx(0.0, abs=1e-15)
    expected = d[1:] - phi * d[:-1]
    np.testing.assert_allclose(resid, expected - expected.mean(), rtol=1e-12)
    var = np.mean(resid**2) / (1.0 - phi**2)
    assert true_sharpe == pytest.approx(x.mean() / np.sqrt(var), rel=1e-12)


def test_pseudo_world_solves_the_yule_walker_equations():
    x = _logistic_ar1(0.4, 400)
    d = x - x.mean()
    acov = np.array([d[: d.size - k] @ d[k:] / d.size for k in range(5)])
    for order in (2, 4):
        a, _, _ = _ar_pseudo_world(x, order)
        expected = linalg.solve_toeplitz(acov[:order], acov[1 : order + 1])
        np.testing.assert_allclose(a, expected, rtol=1e-10)


def test_pseudo_world_order_minimises_aic():
    x = 0.05 + _ar2(0.5, 0.3, 2_000, seed=21)
    d = x - x.mean()
    n = d.size
    max_order = 33  # floor(10 log10(2000))
    acov = np.array([d[: n - k] @ d[k:] / n for k in range(max_order + 1)])
    aic = [n * np.log(acov[0]) if k == 0 else 0.0 for k in range(max_order + 1)]
    for k in range(1, max_order + 1):
        a = linalg.solve_toeplitz(acov[:k], acov[1 : k + 1])
        aic[k] = n * np.log(acov[0] - a @ acov[1 : k + 1]) + 2 * k
    a, _, _ = _ar_pseudo_world(x)
    assert a.size == int(np.argmin(aic))
    assert a.size >= 2
    assert a[:2] == pytest.approx([0.5, 0.3], abs=0.06)


def test_pseudo_world_of_order_zero_resamples_the_returns():
    x = 0.1 + np.random.default_rng(22).standard_normal(1_000)
    a, resid, true_sharpe = _ar_pseudo_world(x, 0)
    assert a.size == 0
    np.testing.assert_allclose(resid, x - x.mean(), rtol=1e-12)
    assert true_sharpe == pytest.approx(x.mean() / x.std(), rel=1e-12)


def test_bias_corrected_pseudo_world_inflates_the_lag_one_autocorrelation():
    x = 0.02 + _logistic_ar1(0.6, 500)
    d = x - x.mean()
    r = (d[1:] @ d[:-1]) / (d @ d)
    a, resid, true_sharpe = _ar_pseudo_world(x, 1, bias_correct=True)
    phi = (500 * r + 1) / 496
    assert a[0] == pytest.approx(phi, rel=1e-12)
    expected = d[1:] - phi * d[:-1]
    np.testing.assert_allclose(resid, expected - expected.mean(), rtol=1e-12)
    var = np.mean(resid**2) / (1.0 - phi**2)
    assert true_sharpe == pytest.approx(x.mean() / np.sqrt(var), rel=1e-12)


@pytest.mark.parametrize("phi", [0.0, 0.5, 0.8])
def test_bias_correction_removes_most_of_the_yule_walker_bias(phi):
    # 4,000 series of 120 bars: the Yule-Walker estimate is low by about
    # (1 + 4 phi) / T, 0.008 to 0.035 here.
    n, reps = 120, 4_000
    e = np.random.default_rng(31).standard_normal((reps, n + 300))
    x = signal.lfilter([1.0], [1.0, -phi], e, axis=1)[:, 300:]
    raw = np.array([_ar_pseudo_world(row, 1)[0][0] for row in x])
    fixed = np.array([_ar_pseudo_world(row, 1, bias_correct=True)[0][0] for row in x])
    se = fixed.std() / np.sqrt(reps)
    assert raw.mean() - phi == pytest.approx(-(1 + 4 * phi) / n, abs=3 * se)
    assert abs(fixed.mean() - phi) < 3 * se


def test_bias_corrected_coefficient_is_capped():
    x = np.cumsum(np.random.default_rng(3).standard_normal(300))
    a, _, _ = _ar_pseudo_world(x, 1, bias_correct=True)
    assert a[0] == pytest.approx(0.97, rel=1e-12)


def test_bias_correction_is_only_for_the_ar1():
    with pytest.raises(ValueError, match="AR\\(1\\)"):
        _ar_pseudo_world(_ar1(0.3, 200, seed=1), 2, bias_correct=True)


@pytest.mark.parametrize("order", [1, 3, "aic"])
def test_pseudo_world_caps_the_largest_root(order):
    # A random walk has a root of almost one at any order.
    x = np.cumsum(np.random.default_rng(3).standard_normal(300))
    a, _, _ = _ar_pseudo_world(x, order)
    assert _root_modulus(a) == pytest.approx(0.97, rel=1e-9)
    if order == 1:
        assert a[0] == pytest.approx(0.97, rel=1e-12)


@pytest.mark.parametrize(
    "coefficients", [[0.7], [-0.5], [0.5, 0.3], [0.5, -0.3, 0.2], [0.0, 0.0, 0.9]]
)
def test_ar_variance_ratio_is_the_sum_of_squared_impulse_responses(coefficients):
    a = np.array(coefficients)
    impulse = np.zeros(5_000)
    impulse[0] = 1.0
    psi = signal.lfilter([1.0], np.concatenate([[1.0], -a]), impulse)
    assert _ar_variance_ratio(a) == pytest.approx(psi @ psi, rel=1e-10)


def test_pseudo_series_have_the_model_mean_and_autocovariances():
    resid = np.random.default_rng(4).standard_normal(400)
    resid -= resid.mean()
    a = np.array([0.5, 0.3])
    x = _simulate_ar(a, resid, 0.3, 2000, 50, np.random.default_rng(5))
    assert x.shape == (50, 2000)
    assert x.mean() == pytest.approx(0.3, abs=0.03)
    d = x - x.mean(axis=1, keepdims=True)
    rho = (d[:, 1:] * d[:, :-1]).sum() / (d * d).sum()
    # Lag-one autocorrelation of an AR(2): a_1 / (1 - a_2).
    assert rho == pytest.approx(0.5 / 0.7, abs=0.01)
    assert x.var() == pytest.approx(np.mean(resid**2) * _ar_variance_ratio(a), rel=0.05)


def test_pseudo_series_without_dependence_are_resampled_residuals():
    resid = np.array([-1.0, 0.0, 1.0])
    x = _simulate_ar(np.empty(0), resid, 2.0, 30, 4, np.random.default_rng(6))
    assert set(np.unique(x)) <= {1.0, 2.0, 3.0}


def test_calibration_reports_every_candidate():
    x = 0.1 + _ar1(0.3, 200, seed=11)
    res = calibrated_block_length(x, n_pseudo=40, n_boot=99, seed=0)
    # Politis-White bound for 200 bars: ceil(min(3 sqrt(200), 200 / 3)) = 43.
    assert res.block_lengths == (1, 2, 3, 4, 6, 8, 12, 16, 24, 32)
    assert len(res.coverage) == len(res.block_lengths)
    assert all(0.0 <= c <= 1.0 for c in res.coverage)
    gaps = np.abs(np.array(res.coverage) - 0.95)
    assert res.block_length == res.block_lengths[int(np.argmin(gaps))]
    assert res.n_pseudo == 40 and res.n_boot == 99 and res.confidence == 0.95
    assert res.plug_in_block_length >= 1


def test_calibration_takes_the_shortest_block_on_ties():
    # One pseudo series covers or not, so at 50% every candidate misses by 0.5.
    x = 0.1 + _ar1(0.0, 100, seed=12)
    res = calibrated_block_length(
        x, confidence=0.5, block_lengths=[8, 3, 3, 5], n_pseudo=1, n_boot=19, seed=0
    )
    assert res.block_lengths == (3, 5, 8)
    assert res.block_length == 3


def test_calibration_chooses_longer_blocks_for_persistent_returns():
    kwargs = {"n_pseudo": 100, "n_boot": 199, "block_lengths": [1, 2, 4, 8, 16, 32]}
    iid = calibrated_block_length(0.1 + _ar1(0.0, 250, seed=13), seed=1, **kwargs)
    persistent = calibrated_block_length(0.2 + _ar1(0.8, 250, seed=13), seed=1, **kwargs)
    assert persistent.ar_coefficients[0] > 0.6
    assert persistent.block_length >= 8
    assert persistent.block_length > iid.block_length
    # Short blocks undercover persistent returns.
    assert persistent.coverage[0] < 0.92


def test_calibration_fits_more_lags_to_overlapping_returns():
    trades = np.random.default_rng(16).standard_normal(254)
    overlapping = 0.5 + np.convolve(trades, np.ones(5), mode="valid")
    kwargs = {"n_pseudo": 20, "n_boot": 49, "block_lengths": [1, 4, 16], "seed": 2}
    aic = calibrated_block_length(overlapping, ar_order="aic", **kwargs)
    ar1 = calibrated_block_length(overlapping, **kwargs)
    assert aic.ar_order > 1
    assert ar1.ar_order == 1
    assert aic.ar_coefficients != ar1.ar_coefficients


def test_bias_corrected_calibration_uses_the_corrected_pseudo_world():
    x = 0.2 + _ar1(0.7, 120, seed=17)
    kwargs = {"n_pseudo": 20, "n_boot": 49, "block_lengths": [2, 8, 24], "seed": 5}
    plain = calibrated_block_length(x, **kwargs)
    fixed = calibrated_block_length(x, bias_correct=True, **kwargs)
    assert not plain.bias_corrected and fixed.bias_corrected
    r = plain.ar_coefficients[0]
    assert fixed.ar_coefficients[0] == pytest.approx((120 * r + 1) / 116, rel=1e-12)
    # More persistent pseudo series: short blocks cover less of them.
    assert fixed.coverage[0] <= plain.coverage[0]


def test_calibration_is_reproducible():
    x = 0.1 + _ar1(0.4, 120, seed=14)
    kwargs = {"n_pseudo": 30, "n_boot": 49, "seed": 3}
    assert calibrated_block_length(x, **kwargs) == calibrated_block_length(x, **kwargs)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"block_lengths": []}, "empty"),
        ({"block_lengths": [0, 2]}, "integers"),
        ({"block_lengths": [2.5]}, "integers"),
        ({"block_lengths": [True]}, "integers"),
        ({"block_lengths": [100]}, "integers"),
        ({"n_pseudo": 0}, "n_pseudo"),
        ({"n_boot": 1}, "n_boot"),
        ({"confidence": 1.0}, "confidence"),
        ({"ar_order": "bic"}, "ar_order"),
        ({"ar_order": -1}, "ar_order"),
        ({"ar_order": 21}, "ar_order"),
        ({"ar_order": 1.5}, "ar_order"),
        ({"ar_order": True}, "ar_order"),
        ({"bias_correct": True, "ar_order": 2}, "bias_correct"),
        ({"bias_correct": True, "ar_order": "aic"}, "bias_correct"),
    ],
)
def test_calibration_rejects_bad_arguments(kwargs, match):
    with pytest.raises(ValueError, match=match):
        calibrated_block_length(_ar1(0.0, 100, seed=0), **kwargs)


def test_calibration_rejects_constant_returns():
    with pytest.raises(ValueError, match="constant"):
        calibrated_block_length(np.full(50, 0.01), n_pseudo=5, n_boot=9)


def test_studentized_interval_with_a_calibrated_block_length():
    x = 0.1 + _ar1(0.5, 80, seed=15)
    res = sharpe_confidence_interval(
        x, n_boot=199, method="studentized", block_length="calibrated", seed=4
    )
    expected = calibrated_block_length(x, seed=np.random.default_rng(4))
    assert res.block_length == expected.block_length
    assert res.method == "studentized"
    assert res.block_length_choice == "calibrated"
    assert res.label == f"studentized (calibrated block length {expected.block_length})"
    assert (res.lower + res.upper) / 2 == pytest.approx(res.sharpe, abs=1e-15)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"block_length": "calibrated"},
        {"block_length": "calibrated", "method": "percentile"},
        {"block_length": "auto", "method": "studentized"},
    ],
)
def test_only_the_studentized_interval_takes_a_calibrated_block_length(kwargs):
    with pytest.raises(ValueError, match="calibrated"):
        sharpe_confidence_interval(_ar1(0.0, 100, seed=0), n_boot=50, **kwargs)
