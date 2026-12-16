import math

import numpy as np
import pytest

from backtest_audit.bootstrap import optimal_block_length, stationary_bootstrap_indices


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
