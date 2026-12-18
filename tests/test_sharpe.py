import math

import numpy as np
import pytest
from scipy.stats import norm

from backtest_audit.sharpe import (
    deflated_sharpe_ratio,
    deflated_sharpe_ratio_effective,
    deflated_sharpe_ratio_from_trials,
    expected_max_sharpe,
    min_track_record_length,
    probabilistic_sharpe_ratio,
    sharpe_standard_error,
)
from backtest_audit.stats import return_moments, sharpe_ratio
from backtest_audit.trials import effective_number_of_trials

# ---------------------------------------------------------------- standard error


def test_standard_error_reduces_to_lo_formula_for_normal_returns():
    sr, t = 0.1, 500
    expected = math.sqrt((1 + sr**2 / 2) / (t - 1))
    assert sharpe_standard_error(sr, t) == pytest.approx(expected)


def test_negative_skew_and_fat_tails_inflate_standard_error():
    base = sharpe_standard_error(0.2, 250)
    assert sharpe_standard_error(0.2, 250, skew=-1.0) > base
    assert sharpe_standard_error(0.2, 250, kurtosis=10.0) > base
    assert sharpe_standard_error(0.2, 250, skew=1.0) < base


def test_standard_error_matches_monte_carlo_for_skewed_returns():
    # Negatively skewed returns: skew = -2, kurtosis = 9, true SR = 0.2.
    rng = np.random.default_rng(7)
    t, reps, true_sr = 500, 4_000, 0.2
    noise = -(rng.exponential(size=(reps, t)) - 1.0)
    samples = true_sr + noise
    srs = samples.mean(axis=1) / samples.std(axis=1, ddof=1)
    empirical = srs.std(ddof=1)
    theory = sharpe_standard_error(true_sr, t, skew=-2.0, kurtosis=9.0)
    assert empirical == pytest.approx(theory, rel=0.05)
    # and the naive normal formula is clearly wrong here
    assert sharpe_standard_error(true_sr, t) < 0.9 * empirical


def test_invalid_moment_combination_raises():
    with pytest.raises(ValueError, match="non-positive"):
        sharpe_standard_error(1.0, 100, skew=5.0, kurtosis=3.0)
    with pytest.raises(ValueError, match="n_obs"):
        sharpe_standard_error(0.1, 1)


# --------------------------------------------------------------------------- PSR


def test_psr_is_one_half_at_the_benchmark():
    assert probabilistic_sharpe_ratio(0.1, 300, benchmark=0.1) == pytest.approx(0.5)


def test_psr_closed_form_value():
    sr, t = 0.08, 1_000
    z = sr * math.sqrt(t - 1) / math.sqrt(1 + sr**2 / 2)
    assert probabilistic_sharpe_ratio(sr, t) == pytest.approx(norm.cdf(z))


def test_psr_with_external_standard_error():
    sr, t = 0.08, 1_000
    se = sharpe_standard_error(sr, t, skew=-1.0, kurtosis=6.0)
    assert probabilistic_sharpe_ratio(sr, t, standard_error=se) == pytest.approx(
        probabilistic_sharpe_ratio(sr, t, skew=-1.0, kurtosis=6.0), rel=1e-15
    )
    # Twice the error halves the z-score, whatever the moments say.
    assert probabilistic_sharpe_ratio(
        sr, t, benchmark=0.02, skew=5.0, standard_error=2 * se
    ) == pytest.approx(norm.cdf(0.06 / (2 * se)))


@pytest.mark.parametrize("se", [0.0, -0.01, math.inf, math.nan])
def test_psr_rejects_invalid_standard_error(se):
    with pytest.raises(ValueError, match="standard_error"):
        probabilistic_sharpe_ratio(0.1, 300, standard_error=se)


def test_psr_increases_with_track_record_and_sharpe():
    assert probabilistic_sharpe_ratio(0.05, 2_000) > probabilistic_sharpe_ratio(0.05, 200)
    assert probabilistic_sharpe_ratio(0.08, 500) > probabilistic_sharpe_ratio(0.04, 500)


def test_psr_penalises_negative_skew():
    assert probabilistic_sharpe_ratio(0.1, 250, skew=-2.0, kurtosis=9.0) < (
        probabilistic_sharpe_ratio(0.1, 250)
    )


def test_psr_is_calibrated_under_the_null():
    # When the true SR equals the benchmark, PSR > 0.95 should happen ~5% of the time.
    rng = np.random.default_rng(11)
    t, reps = 750, 3_000
    samples = rng.normal(0.0, 1.0, size=(reps, t))
    hits = 0
    for row in samples:
        m = return_moments(row)
        p = probabilistic_sharpe_ratio(m.sharpe, m.n_obs, skew=m.skew, kurtosis=m.kurtosis)
        hits += p > 0.95
    assert hits / reps == pytest.approx(0.05, abs=0.015)


# ------------------------------------------------------------------------ MinTRL


@pytest.mark.parametrize("skew,kurt", [(0.0, 3.0), (-1.5, 8.0), (0.5, 4.0)])
@pytest.mark.parametrize("confidence", [0.9, 0.95, 0.99])
def test_psr_at_min_track_record_equals_confidence(skew, kurt, confidence):
    sr, bench = 0.12, 0.02
    n = min_track_record_length(
        sr, benchmark=bench, skew=skew, kurtosis=kurt, confidence=confidence
    )
    p = probabilistic_sharpe_ratio(sr, n, benchmark=bench, skew=skew, kurtosis=kurt)
    assert p == pytest.approx(confidence)


def test_min_track_record_closed_form_normal():
    # daily SR 0.1, normal returns, 95%: 1 + (1 + 0.005) * (1.6449/0.1)^2 ~ 272.9
    n = min_track_record_length(0.1)
    z = norm.ppf(0.95)
    assert n == pytest.approx(1 + 1.005 * (z / 0.1) ** 2)
    assert 272 < n < 274


def test_min_track_record_is_infinite_without_edge():
    assert math.isinf(min_track_record_length(0.05, benchmark=0.05))
    assert math.isinf(min_track_record_length(-0.1))
    with pytest.raises(ValueError):
        min_track_record_length(0.1, confidence=1.0)


# ------------------------------------------------------------ expected max Sharpe


@pytest.mark.parametrize("n", [10, 100, 1_000])
def test_expected_max_matches_monte_carlo_of_gaussian_maxima(n):
    rng = np.random.default_rng(n)
    maxima = rng.standard_normal(size=(20_000, n)).max(axis=1)
    approx = expected_max_sharpe(n, 1.0)
    # The extreme-value approximation is accurate to a few percent for N >= 10.
    assert approx == pytest.approx(maxima.mean(), rel=0.04)


def test_expected_max_scales_and_shifts():
    base = expected_max_sharpe(50, 1.0)
    assert expected_max_sharpe(50, 4.0) == pytest.approx(2 * base)
    assert expected_max_sharpe(50, 1.0, mean_sharpe=0.3) == pytest.approx(base + 0.3)
    assert expected_max_sharpe(1, 1.0) == 0.0
    assert expected_max_sharpe(200, 1.0) > expected_max_sharpe(20, 1.0)
    with pytest.raises(ValueError):
        expected_max_sharpe(0, 1.0)
    with pytest.raises(ValueError):
        expected_max_sharpe(10, -1.0)


# --------------------------------------------------------------------------- DSR


def test_dsr_with_one_trial_equals_psr_against_zero():
    res = deflated_sharpe_ratio(0.07, 500, n_trials=1, sharpe_variance=0.01)
    assert res.dsr == pytest.approx(probabilistic_sharpe_ratio(0.07, 500))
    assert res.expected_max_sharpe == 0.0


def test_dsr_decreases_with_more_trials_and_more_dispersion():
    kw = dict(skew=-0.5, kurtosis=5.0)
    few = deflated_sharpe_ratio(0.1, 1_000, n_trials=5, sharpe_variance=0.001, **kw)
    many = deflated_sharpe_ratio(0.1, 1_000, n_trials=500, sharpe_variance=0.001, **kw)
    wide = deflated_sharpe_ratio(0.1, 1_000, n_trials=5, sharpe_variance=0.004, **kw)
    assert many.dsr < few.dsr
    assert wide.dsr < few.dsr


def test_dsr_definition():
    res = deflated_sharpe_ratio(
        0.09, 1_250, n_trials=100, sharpe_variance=0.0004, skew=-1.0, kurtosis=6.0
    )
    sr0 = expected_max_sharpe(100, 0.0004)
    assert res.expected_max_sharpe == pytest.approx(sr0)
    assert res.dsr == pytest.approx(
        probabilistic_sharpe_ratio(0.09, 1_250, benchmark=sr0, skew=-1.0, kurtosis=6.0)
    )
    assert res.passed(0.5) is (res.dsr >= 0.5)


def test_dsr_with_external_standard_error():
    kwargs = {"n_trials": 100, "sharpe_variance": 0.0004}
    res = deflated_sharpe_ratio(0.09, 1_250, standard_error=0.05, **kwargs)
    sr0 = expected_max_sharpe(100, 0.0004)
    assert res.expected_max_sharpe == pytest.approx(sr0)
    assert res.dsr == pytest.approx(norm.cdf((0.09 - sr0) / 0.05))
    assert res.dsr < deflated_sharpe_ratio(0.09, 1_250, **kwargs).dsr


def test_best_of_many_noise_strategies_is_deflated():
    # 200 zero-edge strategies over 4 years of daily data: the best one looks
    # significant on its own (PSR > 0.95) but the DSR exposes the selection.
    rng = np.random.default_rng(2024)
    trials = rng.normal(0.0, 0.01, size=(1_000, 200))
    res = deflated_sharpe_ratio_from_trials(trials)
    best = trials[:, int(np.argmax([sharpe_ratio(c) for c in trials.T]))]
    m = return_moments(best)
    assert probabilistic_sharpe_ratio(m.sharpe, m.n_obs) > 0.95
    assert res.dsr < 0.9  # roughly a coin flip, far from significant
    assert not res.passed()


def test_genuine_edge_survives_deflation():
    rng = np.random.default_rng(5)
    trials = rng.normal(0.0, 0.01, size=(2_000, 50))
    trials[:, 17] += 0.0012  # daily SR ~ 0.12 (~1.9 annualised)
    res = deflated_sharpe_ratio_from_trials(trials)
    assert res.sharpe == pytest.approx(sharpe_ratio(trials[:, 17]))
    assert res.passed(0.95)


def test_from_trials_respects_selected_and_n_trials():
    rng = np.random.default_rng(3)
    trials = rng.normal(0.0005, 0.01, size=(500, 10))
    res = deflated_sharpe_ratio_from_trials(trials, selected=3, n_trials=4)
    assert res.sharpe == pytest.approx(sharpe_ratio(trials[:, 3]))
    assert res.n_trials == 4


@pytest.mark.parametrize(
    "bad,kwargs",
    [
        (np.zeros(10), {}),
        (np.ones((10, 1)), {}),
        (np.full((10, 3), np.nan), {}),
        (np.random.default_rng(0).normal(size=(10, 3)), {"selected": 5}),
    ],
)
def test_from_trials_validation(bad, kwargs):
    with pytest.raises(ValueError):
        deflated_sharpe_ratio_from_trials(bad, **kwargs)


# ------------------------------------------------------- correlated trials


def test_effective_trials_ignore_duplicated_configurations():
    rng = np.random.default_rng(11)
    base = rng.normal(0.0, 0.01, size=(1_500, 4))
    base[:, 1] += 0.0008
    copies = np.repeat(base, 25, axis=1)  # each idea tried at 25 leverages
    copies *= np.tile(np.linspace(0.5, 2.0, 25), 4)
    small = deflated_sharpe_ratio_from_trials(base, n_trials=effective_number_of_trials(base))
    big = deflated_sharpe_ratio_from_trials(copies, n_trials=effective_number_of_trials(copies))
    assert big.n_trials == pytest.approx(small.n_trials, rel=0.02)
    assert big.dsr == pytest.approx(small.dsr, abs=0.005)
    # Counting every copy as a trial deflates far more.
    assert deflated_sharpe_ratio_from_trials(copies).dsr < big.dsr - 0.1


def test_effective_trials_match_the_default_for_independent_trials():
    # Without skill the cross-sectional variance estimates the null variance
    # 1 / (T - 1), so both benchmarks agree up to the noise in that estimate
    # (about 4% in the standard deviation for 400 trials).
    trials = np.random.default_rng(12).normal(0.0, 0.01, size=(2_000, 400))
    eff = deflated_sharpe_ratio_from_trials(trials, n_trials=effective_number_of_trials(trials))
    default = deflated_sharpe_ratio_from_trials(trials)
    assert eff.n_trials == pytest.approx(400, rel=0.05)
    assert eff.sharpe_variance == pytest.approx(1 / 1_999)
    assert eff.expected_max_sharpe == pytest.approx(default.expected_max_sharpe, rel=0.08)


def test_skill_dispersion_makes_the_default_benchmark_stricter():
    # The cross-sectional variance includes the spread of true Sharpe ratios;
    # the null variance does not.
    rng = np.random.default_rng(16)
    trials = rng.normal(0.0, 0.01, size=(2_000, 50))
    trials[:, :10] += np.linspace(0.0, 0.001, 10)
    eff = deflated_sharpe_ratio_from_trials(trials, n_trials=effective_number_of_trials(trials))
    assert eff.expected_max_sharpe < deflated_sharpe_ratio_from_trials(trials).expected_max_sharpe


def test_effective_trials_keep_the_null_rejection_rate_below_nominal():
    # Two independent ideas with 50 variants each (within-idea correlation 0.9),
    # no skill anywhere. Clustering would call this 2 trials and reject about
    # 10% of the time at 95%; the selection inside each idea must count too.
    rng = np.random.default_rng(13)
    t, reps, rejections = 1_000, 150, 0
    for _ in range(reps):
        common = np.repeat(rng.standard_normal((t, 2)), 50, axis=1)
        r = 0.01 * (math.sqrt(0.9) * common + math.sqrt(0.1) * rng.standard_normal((t, 100)))
        eff = effective_number_of_trials(r, n_draws=2_000)
        rejections += deflated_sharpe_ratio_from_trials(r, n_trials=eff).passed()
    assert rejections / reps <= 0.06


def test_effective_dsr_definition_and_null_standard_error():
    trials = effective_number_of_trials(np.random.default_rng(14).normal(size=(300, 8)))
    res = deflated_sharpe_ratio_effective(0.15, 300, trials)
    sr0 = trials.expected_max / math.sqrt(299)
    assert res.expected_max_sharpe == pytest.approx(sr0)
    assert res.dsr == pytest.approx(probabilistic_sharpe_ratio(0.15, 300, benchmark=sr0))
    se0 = 2 / math.sqrt(299)
    wider = deflated_sharpe_ratio_effective(0.15, 300, trials, null_standard_error=se0)
    assert wider.expected_max_sharpe == pytest.approx(2 * sr0)
    assert wider.dsr < res.dsr
    with pytest.raises(ValueError, match="null_standard_error"):
        deflated_sharpe_ratio_effective(0.15, 300, trials, null_standard_error=0.0)


def test_effective_trials_must_come_from_the_same_matrix():
    rng = np.random.default_rng(15)
    eff = effective_number_of_trials(rng.normal(size=(100, 5)))
    with pytest.raises(ValueError, match="estimated from 5 trials"):
        deflated_sharpe_ratio_from_trials(rng.normal(size=(100, 6)), n_trials=eff)
