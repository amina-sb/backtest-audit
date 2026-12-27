import math

import numpy as np
import pytest

from backtest_audit.hac import (
    _sharpe_influence,
    andrews_bandwidth,
    lead_lag_offsets,
    long_run_correlation,
    long_run_variance,
    multivariate_bandwidth,
    newey_west_bandwidth,
    quadratic_spectral_kernel,
    sharpe_hac_standard_error,
)
from backtest_audit.sharpe import sharpe_standard_error
from backtest_audit.stats import sharpe_ratio


def _ar1(phi: float, n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    e = rng.standard_normal(n + 200)
    x = np.empty_like(e)
    x[0] = e[0]
    for t in range(1, e.size):
        x[t] = phi * x[t - 1] + e[t]
    return x[200:]


def _logistic_ar1(phi: float, n: int) -> np.ndarray:
    """AR(1) driven by the chaotic logistic map: deterministic, no RNG involved."""
    z, prev, out = 0.3, 0.0, []
    for _ in range(n):
        z = 3.99 * z * (1.0 - z)
        prev = phi * prev + (z - 0.5)
        out.append(prev)
    return np.array(out)


# ---------------------------------------------------------------- kernel


def test_kernel_values():
    k = quadratic_spectral_kernel(np.array([0.0, 1e-9, -0.5, 0.5, 1.0]))
    assert k[0] == 1.0
    assert k[1] == pytest.approx(1.0, abs=1e-15)
    assert k[2] == k[3]
    # 3 / z^2 (sin z / z - cos z) at z = 6 pi / 5.
    z = 6 * math.pi / 5
    assert k[4] == pytest.approx(3 / z**2 * (math.sin(z) / z - math.cos(z)), rel=1e-15)


def test_kernel_is_continuous_where_the_series_takes_over():
    x = np.array([0.02 - 1e-12, 0.02, 0.02 + 1e-12])
    k = quadratic_spectral_kernel(x)
    assert np.ptp(k) < 1e-12


# ---------------------------------------------------------------- long-run variance


# (phi, n, Andrews bandwidth, long-run variance, prewhitened long-run variance)
# from the `arch` package: QuadraticSpectral(x, bandwidth_method="andrews") and
# PreWhitenedRecolored(x, lags=1, kernel="QuadraticSpectral", bandwidth_method="andrews").
_ARCH_REFERENCE = [
    (0.0, 500, 2.454017338469552, 0.08262670426479832, 0.08549730581221514),
    (0.5, 500, 5.014259222297714, 0.17517518660155784, 0.2277443716685126),
    (0.9, 300, 18.006077549372474, 2.8348295767575085, 2.2485479805459),
    (-0.5, 400, 3.236567411186161, 0.02906662878473082, 0.037759070342662085),
]


@pytest.mark.parametrize(("phi", "n", "bw", "lrv", "lrv_pw"), _ARCH_REFERENCE)
def test_long_run_variance_matches_reference_values(phi, n, bw, lrv, lrv_pw):
    x = _logistic_ar1(phi, n)
    assert andrews_bandwidth(x) == pytest.approx(bw, rel=1e-12)
    assert long_run_variance(x, prewhiten=False) == pytest.approx(lrv, rel=1e-12)
    assert long_run_variance(x, prewhiten=True) == pytest.approx(lrv_pw, rel=1e-12)


# (phi, n, Newey-West bandwidth, long-run variance, prewhitened long-run variance)
# from `arch` 9.0: QuadraticSpectral(x, bandwidth_method="newey-west") and
# PreWhitenedRecolored(x, lags=1, kernel="QuadraticSpectral", bandwidth_method="newey-west").
_ARCH_NEWEY_WEST = [
    (0.0, 500, 11.615732243532316, 0.04590587592426743, 0.04539068821380704),
    (0.5, 500, 4.448130890815193, 0.17603957678996013, 0.19026120054822712),
    (0.9, 300, 8.318923654338617, 1.9361217342380999, 2.5736990926381096),
    (-0.5, 400, 6.953971041332098, 0.024517536023887954, 0.02215953704338714),
]


@pytest.mark.parametrize(("phi", "n", "bw", "lrv", "lrv_pw"), _ARCH_NEWEY_WEST)
def test_newey_west_matches_reference_values(phi, n, bw, lrv, lrv_pw):
    x = _logistic_ar1(phi, n)
    # arch uses Newey & West's own pilot for the QS kernel, floor(4 (T / 100)^(2/25))
    pilot = int(4 * (n / 100) ** (2 / 25))
    got_bw = newey_west_bandwidth(x, pilot_lags=pilot)
    assert got_bw == pytest.approx(bw, rel=1e-12)
    assert long_run_variance(x, bandwidth=got_bw) == pytest.approx(lrv, rel=1e-12)
    resid = x[1:] - x[1:].mean()
    a = float(resid @ (x[:-1] - x[:-1].mean()) / ((x[:-1] - x[:-1].mean()) ** 2).sum())
    resid -= a * (x[:-1] - x[:-1].mean())
    pw_bw = newey_west_bandwidth(resid, pilot_lags=int(4 * (resid.size / 100) ** (2 / 25)))
    got = long_run_variance(x, prewhiten=True, bandwidth=pw_bw)
    assert got == pytest.approx(lrv_pw, rel=1e-12)


def test_newey_west_rule_uses_the_long_pilot():
    x = _logistic_ar1(0.5, 1_000)
    assert newey_west_bandwidth(x) == newey_west_bandwidth(x, pilot_lags=20)
    expected = long_run_variance(x, bandwidth=newey_west_bandwidth(x))
    assert long_run_variance(x, bandwidth="newey_west") == expected


def test_newey_west_is_the_multivariate_bandwidth_of_copies():
    x = _ar1(0.5, 1_000, 9)
    copies = np.column_stack([x, 2.0 * x])
    got = newey_west_bandwidth(x, pilot_lags=4)
    assert got == pytest.approx(multivariate_bandwidth(copies), rel=1e-12)


def test_newey_west_pilot_lags():
    x = _ar1(0.3, 1_000, 4)
    assert newey_west_bandwidth(x, pilot_lags=20) == newey_west_bandwidth(x)
    assert newey_west_bandwidth(x, pilot_lags=4) != newey_west_bandwidth(x)
    for bad in (0, 1_000, 2.5, True):
        with pytest.raises(ValueError, match="pilot_lags"):
            newey_west_bandwidth(x, pilot_lags=bad)


def test_newey_west_bandwidth_is_capped():
    # Alternating blocks of a deterministic series: the pilot sums nearly cancel.
    x = np.tile([1.0, 1.0, 1.0, -1.0, -1.0, -1.0], 50) + 1e-3 * _ar1(0.0, 300, 2)
    cap = andrews_bandwidth(_ar1(0.999, 300, 3))  # rho is capped at 0.97
    assert newey_west_bandwidth(x) <= cap * (1 + 1e-12)


def test_newey_west_bandwidth_rejects_a_constant_series():
    with pytest.raises(ValueError, match="constant"):
        newey_west_bandwidth(np.ones(50))


def test_unknown_bandwidth_rule_is_an_error():
    x = _ar1(0.5, 300, seed=0)
    assert long_run_variance(x, bandwidth="andrews") == long_run_variance(x)
    for bad in ("nw", -1.0, math.inf):
        with pytest.raises(ValueError, match="bandwidth"):
            long_run_variance(x, bandwidth=bad)


def test_fixed_bandwidth_matches_reference_value():
    x = _logistic_ar1(0.5, 500)
    got = long_run_variance(x, prewhiten=False, bandwidth=7.5)
    assert got == pytest.approx(0.18171124897802013, rel=1e-12)


def test_zero_bandwidth_is_the_variance():
    x = _ar1(0.5, 300, seed=0)
    assert long_run_variance(x, prewhiten=False, bandwidth=0.0) == pytest.approx(x.var())


@pytest.mark.parametrize("prewhiten", [False, True])
@pytest.mark.parametrize("phi", [0.0, 0.3, 0.6])
def test_long_run_variance_of_ar1(phi, prewhiten):
    # Unit-variance innovations: sum_k Gamma(k) = 1 / (1 - phi)^2.
    estimates = [
        long_run_variance(_ar1(phi, 4000, seed), prewhiten=prewhiten) for seed in range(10)
    ]
    assert np.median(estimates) == pytest.approx(1 / (1 - phi) ** 2, rel=0.1)


def _overlapping(window: int, n: int, seed: int) -> np.ndarray:
    """Daily returns of a position held for `window` days, one new trade a day."""
    e = np.random.default_rng(seed).standard_normal(n + window - 1)
    return np.convolve(e, np.ones(window) / window, mode="valid")


def test_long_run_variance_of_overlapping_returns():
    # The window's weights sum to 1, so sum_k Gamma(k) is the innovation
    # variance, 1. Prewhitening overstates it: the default does not prewhiten.
    plain = [long_run_variance(_overlapping(5, 2000, seed)) for seed in range(10)]
    pw = [long_run_variance(_overlapping(5, 2000, seed), prewhiten=True) for seed in range(10)]
    assert np.median(plain) == pytest.approx(1.0, rel=0.1)
    assert np.median(pw) > 1.6


def test_prewhitening_coefficient_is_capped():
    # A random walk has an AR(1) coefficient near 1; capped at 0.97 the
    # recoloring factor stays finite.
    x = np.cumsum(np.random.default_rng(1).standard_normal(500))
    assert math.isfinite(long_run_variance(x, prewhiten=True))


def test_series_explained_by_the_prewhitening_has_zero_long_run_variance():
    x = np.zeros(20)
    x[0] = 1.0
    assert long_run_variance(x, prewhiten=True) == 0.0
    # Without prewhitening the fitted AR(1) coefficient is 0, so is the bandwidth.
    assert long_run_variance(x) == pytest.approx(x.var())


def test_bandwidth_is_finite_when_the_ar1_estimate_exceeds_one():
    # A 20-bar moving average of 60 bars: the OLS slope with separate means for
    # lag and lead comes out above 1, where Andrews' formula is undefined.
    e = np.random.default_rng(134).standard_normal(79)
    x = np.convolve(e, np.ones(20) / 20, mode="valid")
    lag, lead = x[:-1] - x[:-1].mean(), x[1:] - x[1:].mean()
    assert lag @ lead / (lag @ lag) > 1.0
    alpha = 4 * 0.97**2 / 0.03**4
    assert andrews_bandwidth(x) == pytest.approx(1.3221 * (alpha * x.size) ** 0.2)
    assert math.isfinite(long_run_variance(x))


def test_long_run_variance_rejects_bad_input():
    with pytest.raises(ValueError, match="constant"):
        long_run_variance(np.ones(20))
    with pytest.raises(ValueError, match="bandwidth"):
        long_run_variance(_ar1(0.0, 50, seed=0), bandwidth=-1.0)
    with pytest.raises(ValueError, match="NaN"):
        long_run_variance([0.1, np.nan, 0.2, 0.3])


# ---------------------------------------------------------------- Sharpe ratio


def test_influence_is_the_derivative_towards_each_observation():
    # Moving weight eps from the sample to observation t changes the moments to
    # (1 - eps) m + eps (x_t, x_t^2); the Sharpe ratio changes by eps * z_t.
    x = 0.3 + _ar1(0.2, 200, seed=2)
    z = _sharpe_influence(x)
    m1, m2 = x.mean(), (x * x).mean()
    eps = 1e-7
    for t in (0, 57, 199):
        a = (1 - eps) * m1 + eps * x[t]
        b = (1 - eps) * m2 + eps * x[t] ** 2
        numeric = (a / math.sqrt(b - a * a) - m1 / math.sqrt(m2 - m1 * m1)) / eps
        assert numeric == pytest.approx(z[t], rel=1e-5)
    assert z.mean() == pytest.approx(0.0, abs=1e-12)


def test_influence_survives_a_large_mean():
    x = _ar1(0.0, 500, seed=6)
    shifted = _sharpe_influence(1e4 + x)
    assert np.all(np.isfinite(shifted))
    with pytest.raises(ValueError, match="zero variance"):
        _sharpe_influence(np.full(10, 1e4))


def test_iid_returns_match_lo():
    ratios = []
    for seed in range(10):
        x = 0.1 + np.random.default_rng(seed).standard_normal(5000)
        lo = sharpe_standard_error(sharpe_ratio(x), x.size)
        ratios.append(sharpe_hac_standard_error(x) / lo)
    assert np.median(ratios) == pytest.approx(1.0, abs=0.05)


@pytest.mark.parametrize("phi", [0.3, 0.6])
def test_autocorrelation_raises_the_standard_error(phi):
    # Small Sharpe ratio: the ratio to the i.i.d. error tends to sqrt((1 + phi) / (1 - phi)).
    ratios = []
    for seed in range(10):
        x = _ar1(phi, 4000, seed)
        lo = sharpe_standard_error(sharpe_ratio(x), x.size)
        ratios.append(sharpe_hac_standard_error(x) / lo)
    assert np.median(ratios) == pytest.approx(math.sqrt((1 + phi) / (1 - phi)), rel=0.1)


def _garch(rng: np.random.Generator, t: int) -> np.ndarray:
    # GARCH(1, 1) with omega = 0.05, alpha = 0.1, beta = 0.85: unit variance.
    e = rng.standard_normal(t)
    x = np.empty(t)
    h = 1.0
    for i in range(t):
        if i:
            h = 0.05 + 0.1 * x[i - 1] ** 2 + 0.85 * h
        x[i] = math.sqrt(h) * e[i]
    return x


def test_newey_west_sees_persistent_volatility_at_large_sharpe_ratios():
    # At a per-period Sharpe ratio of 0.5 the variance term of the influence
    # series matters, and GARCH autocorrelates it beyond lag one, which the
    # AR(1) plug-in does not see. Over 1,000 paths the Andrews error is 0.69
    # and the Newey-West error 0.85 of the simulated one (docs/design.md, section 2).
    rng = np.random.default_rng(21)
    ratios = []
    for _ in range(12):
        x = _garch(rng, 5_000) + 0.5
        andrews = sharpe_hac_standard_error(x)
        assert sharpe_hac_standard_error(x, bandwidth="andrews") == andrews
        ratios.append(sharpe_hac_standard_error(x, bandwidth="newey_west") / andrews)
    assert np.median(ratios) > 1.1


def test_risk_free_rate_is_subtracted():
    x = 0.01 + 0.02 * _ar1(0.2, 500, seed=4)
    assert sharpe_hac_standard_error(x, risk_free=0.01) == pytest.approx(
        sharpe_hac_standard_error(x - 0.01)
    )


def test_standard_error_does_not_depend_on_the_return_units():
    x = 0.05 + _ar1(0.4, 1000, seed=5)
    assert sharpe_hac_standard_error(0.01 * x) == pytest.approx(sharpe_hac_standard_error(x))


def test_constant_returns_are_an_error():
    with pytest.raises(ValueError, match="zero variance"):
        sharpe_hac_standard_error(np.full(50, 0.01))


# ---------------------------------------------------------------- long-run correlation


def _direct_long_run_covariance(x: np.ndarray, bandwidth: float) -> np.ndarray:
    d = x - x.mean(axis=0)
    t = d.shape[0]
    cov = d.T @ d / t
    for j in range(1, t):
        g = d[j:].T @ d[:-j] / t
        cov += quadratic_spectral_kernel(np.array([j / bandwidth]))[0] * (g + g.T)
    return cov


def test_long_run_correlation_matches_the_sum_over_lags():
    rng = np.random.default_rng(3)
    x = rng.standard_normal((120, 4)) + np.array([0.1, -2.0, 0.0, 5.0])
    x[:, 1] += 0.7 * np.roll(x[:, 0], 2)
    cov = _direct_long_run_covariance(x, 6.0)
    expected = cov / np.sqrt(np.outer(np.diag(cov), np.diag(cov)))
    np.testing.assert_allclose(long_run_correlation(x, bandwidth=6.0), expected, atol=1e-12)


def test_diagonal_is_the_long_run_variance_of_each_column():
    from backtest_audit.hac import _kernel_long_run_covariance

    x = np.column_stack([_ar1(0.4, 500, 1), _ar1(-0.2, 500, 2), _ar1(0.0, 500, 3)])
    cov = _kernel_long_run_covariance(x - x.mean(axis=0), 4.5)
    lrv = [long_run_variance(c, bandwidth=4.5) for c in x.T]
    np.testing.assert_allclose(np.diag(cov), lrv, rtol=1e-12)


def test_zero_bandwidth_is_the_correlation_of_the_returns():
    rng = np.random.default_rng(4)
    x = rng.standard_normal((200, 5)) @ rng.standard_normal((5, 5))
    np.testing.assert_allclose(
        long_run_correlation(x, bandwidth=0.0), np.corrcoef(x, rowvar=False), atol=1e-12
    )


def test_a_shifted_copy_is_correlated_in_the_long_run():
    rng = np.random.default_rng(5)
    e = rng.standard_normal(2_001)
    x = np.column_stack([e[1:], e[:-1], rng.standard_normal(2_000)])
    corr = long_run_correlation(x, bandwidth=8.0)
    assert abs(np.corrcoef(x, rowvar=False)[0, 1]) < 0.05
    # QS weight at lag 1 with bandwidth 8 is 0.98
    assert corr[0, 1] == pytest.approx(0.98, abs=0.05)
    assert abs(corr[0, 2]) < 0.3


def test_long_run_correlation_ignores_location_and_scale():
    x = np.column_stack([_ar1(0.3, 300, 6), _ar1(0.5, 300, 7)])
    corr = long_run_correlation(x, bandwidth=3.0)
    np.testing.assert_allclose(
        long_run_correlation(x * [100.0, 0.01] + [5.0, -3.0], bandwidth=3.0), corr, atol=1e-12
    )
    assert corr[0, 0] == corr[1, 1] == 1.0


def test_long_run_correlation_rejects_bad_input():
    x = np.random.default_rng(8).standard_normal((50, 3))
    with pytest.raises(ValueError, match="2-D"):
        long_run_correlation(x[:, 0], bandwidth=1.0)
    with pytest.raises(ValueError, match="3 observations"):
        long_run_correlation(x[:2], bandwidth=1.0)
    with pytest.raises(ValueError, match="bandwidth"):
        long_run_correlation(x, bandwidth=-1.0)
    flat = x.copy()
    flat[:, 1] = 0.5
    with pytest.raises(ValueError, match="zero variance"):
        long_run_correlation(flat, bandwidth=1.0)
    holes = x.copy()
    holes[3, 0] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        long_run_correlation(holes, bandwidth=1.0)


def test_bandwidth_of_copies_is_the_univariate_plug_in():
    x = _ar1(0.5, 1_000, 9)
    z = (x - x.mean()) / x.std()
    n_lags = 4  # floor(4 * 10^0.08)
    gamma = np.array([z[j:] @ z[: z.size - j] / z.size for j in range(n_lags + 1)])
    s0 = gamma[0] + 2.0 * gamma[1:].sum()
    s2 = 2.0 * (np.arange(1, n_lags + 1) ** 2 * gamma[1:]).sum()
    expected = 1.3221 * ((s2 / s0) ** 2 * x.size) ** 0.2
    copies = np.column_stack([x, 2.0 * x, x - 1.0])
    assert multivariate_bandwidth(copies) == pytest.approx(expected, rel=1e-12)


def test_lead_lag_lengthens_the_bandwidth():
    rng = np.random.default_rng(10)
    e = rng.standard_normal((1_003, 5))
    independent = e[3:]
    lagged = np.hstack([e[3 - lag : e.shape[0] - lag] for lag in range(4)])
    assert multivariate_bandwidth(lagged) > 1.3 * multivariate_bandwidth(independent)


def test_bandwidth_grows_with_autocorrelation():
    bws = [
        multivariate_bandwidth(np.column_stack([_ar1(phi, 1_000, 11), _ar1(phi, 1_000, 12)]))
        for phi in (0.2, 0.5, 0.8)
    ]
    assert bws[0] < bws[1] < bws[2]


def test_default_correlation_uses_the_multivariate_bandwidth():
    x = np.column_stack([_ar1(0.3, 400, 13), _ar1(0.3, 400, 14), _ar1(0.6, 400, 15)])
    np.testing.assert_array_equal(
        long_run_correlation(x), long_run_correlation(x, bandwidth=multivariate_bandwidth(x))
    )


# ---------------------------------------------------------------- lead-lag offsets


def _delayed(e: np.ndarray, delays: list[int]) -> np.ndarray:
    """Columns ``r_t = e_t-d`` for each delay ``d``, all of length ``len(e) - max(delays)``."""
    top = max(delays)
    return np.column_stack([e[top - d : e.size - d] for d in delays])


def test_offsets_recover_the_delays_of_lagged_copies():
    rng = np.random.default_rng(20)
    a, b = rng.standard_normal(1_010), rng.standard_normal(1_010)
    noise = rng.standard_normal((1_000, 1))
    x = np.hstack([_delayed(a, [0, 3, 7])[:1_000], _delayed(b, [2, 0])[:1_000], noise])
    np.testing.assert_array_equal(lead_lag_offsets(x, 8), [0, 3, 7, 2, 0, 0])


def test_offsets_see_a_copy_with_the_opposite_sign():
    e = np.random.default_rng(21).standard_normal(805)
    x = _delayed(e, [0, 5]) * [1.0, -2.0] + [0.0, 3.0]
    np.testing.assert_array_equal(lead_lag_offsets(x, 5), [0, 5])


def test_unrelated_and_contemporaneous_columns_keep_offset_zero():
    rng = np.random.default_rng(22)
    # By design about 1% of unrelated pairs are linked by chance; this seed has
    # one such link among 45 pairs, which moves a single column.
    independent = rng.standard_normal((1_000, 10))
    assert np.count_nonzero(lead_lag_offsets(independent, 10)) <= 1
    common = rng.standard_normal((1_000, 1))
    correlated = common + rng.standard_normal((1_000, 6))
    np.testing.assert_array_equal(lead_lag_offsets(correlated, 10), np.zeros(6))
    copies = np.column_stack([common[:, 0], common[:, 0]])
    np.testing.assert_array_equal(lead_lag_offsets(copies, 3), [0, 0])


def test_strongest_relations_decide_conflicting_lags():
    # c is mostly b, which is a delayed by 4; a weak direct link from a to c at
    # lag 1 must not override the chain through b.
    rng = np.random.default_rng(23)
    a = rng.standard_normal(2_010)
    x = _delayed(a, [0, 4, 1])
    x[:, 2] = 0.3 * x[:, 2] + x[:, 1] + 0.3 * rng.standard_normal(x.shape[0])
    np.testing.assert_array_equal(lead_lag_offsets(x, 6), [0, 4, 4])


def test_zero_max_lag_and_invalid_values():
    x = np.random.default_rng(24).standard_normal((40, 3))
    np.testing.assert_array_equal(lead_lag_offsets(x, 0), np.zeros(3))
    with pytest.raises(ValueError, match="max_lag"):
        lead_lag_offsets(x, -1)
    with pytest.raises(ValueError, match="max_lag"):
        lead_lag_offsets(x, 20)
    with pytest.raises(TypeError, match="integer"):
        lead_lag_offsets(x, 2.5)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="integer"):
        lead_lag_offsets(x, True)


def test_aligned_estimate_centres_each_kernel_on_the_lag_between_columns():
    from backtest_audit.hac import _kernel_long_run_covariance

    rng = np.random.default_rng(25)
    x = rng.standard_normal((90, 3))
    d = x - x.mean(axis=0)
    t = d.shape[0]
    offsets = np.array([0, 4, -2])
    expected = np.empty((3, 3))
    for a in range(3):
        for b in range(3):
            shift = offsets[a] - offsets[b]
            total = 0.0
            for i in range(-(t - 1), t):
                gamma = d[i:, a] @ d[: t - i, b] / t if i >= 0 else d[: t + i, a] @ d[-i:, b] / t
                total += quadratic_spectral_kernel(np.array([(i - shift) / 5.0]))[0] * gamma
            expected[a, b] = total
    actual = _kernel_long_run_covariance(d, 5.0, offsets)
    np.testing.assert_allclose(actual, 0.5 * (expected + expected.T), atol=1e-12)
    np.testing.assert_allclose(np.diag(actual), np.diag(_kernel_long_run_covariance(d, 5.0)))


def test_alignment_makes_distant_copies_count_as_one():
    rng = np.random.default_rng(26)
    e = rng.standard_normal(1_012)
    x = np.column_stack([_delayed(e, [0, 4, 8, 12]), rng.standard_normal(1_000)])
    unaligned = long_run_correlation(x)
    aligned = long_run_correlation(x, max_lag=12)
    copies = np.triu_indices(4, 1)
    assert unaligned[copies].min() < 0.5
    assert aligned[copies].min() > 0.95
    assert np.abs(aligned[:4, 4]).max() < 0.15
    assert np.linalg.eigvalsh(aligned).min() > -1e-10


def test_alignment_leaves_unrelated_columns_alone():
    x = np.random.default_rng(27).standard_normal((500, 6))
    np.testing.assert_array_equal(lead_lag_offsets(x, 5), np.zeros(6))
    np.testing.assert_array_equal(long_run_correlation(x, max_lag=5), long_run_correlation(x))
    np.testing.assert_array_equal(long_run_correlation(x, max_lag=0), long_run_correlation(x))


def test_long_run_correlation_rejects_a_bad_max_lag():
    x = np.random.default_rng(28).standard_normal((30, 2))
    with pytest.raises(ValueError, match="max_lag"):
        long_run_correlation(x, max_lag=15)
