import math

import numpy as np
import pytest

from backtest_audit.hac import (
    andrews_bandwidth,
    long_run_variance,
    quadratic_spectral_kernel,
)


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
    assert long_run_variance(x) == pytest.approx(lrv_pw, rel=1e-12)


def test_fixed_bandwidth_matches_reference_value():
    x = _logistic_ar1(0.5, 500)
    got = long_run_variance(x, prewhiten=False, bandwidth=7.5)
    assert got == pytest.approx(0.18171124897802013, rel=1e-12)


def test_zero_bandwidth_is_the_variance():
    x = _ar1(0.5, 300, seed=0)
    assert long_run_variance(x, prewhiten=False, bandwidth=0.0) == pytest.approx(x.var())


@pytest.mark.parametrize("phi", [0.0, 0.3, 0.6])
def test_long_run_variance_of_ar1(phi):
    # Unit-variance innovations: sum_k Gamma(k) = 1 / (1 - phi)^2.
    estimates = [long_run_variance(_ar1(phi, 4000, seed)) for seed in range(10)]
    assert np.median(estimates) == pytest.approx(1 / (1 - phi) ** 2, rel=0.1)


def test_prewhitening_coefficient_is_capped():
    # A random walk has an AR(1) coefficient near 1; capped at 0.97 the
    # recoloring factor stays finite.
    x = np.cumsum(np.random.default_rng(1).standard_normal(500))
    assert math.isfinite(long_run_variance(x))


def test_long_run_variance_rejects_bad_input():
    with pytest.raises(ValueError, match="constant"):
        long_run_variance(np.ones(20))
    with pytest.raises(ValueError, match="bandwidth"):
        long_run_variance(_ar1(0.0, 50, seed=0), bandwidth=-1.0)
    with pytest.raises(ValueError, match="NaN"):
        long_run_variance([0.1, np.nan, 0.2, 0.3])
