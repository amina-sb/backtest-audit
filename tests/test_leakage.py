import numpy as np
import pytest

from backtest_audit.leakage import future_perturbation_test


@pytest.fixture(scope="module")
def prices():
    rng = np.random.default_rng(0)
    return 100 * np.exp(np.cumsum(rng.normal(0.0003, 0.01, size=500)))


def trailing_mean(x, w=20):
    c = np.cumsum(np.insert(x, 0, 0.0))
    out = np.full(x.shape[0], np.nan)
    out[w - 1 :] = (c[w:] - c[:-w]) / w
    return out


def momentum_signal(p):
    """Causal: price above its trailing 20-day mean -> long."""
    return np.sign(p - trailing_mean(p))


# ------------------------------------------------------------- causal signals


def test_causal_numpy_signal_passes(prices):
    res = future_perturbation_test(momentum_signal, prices)
    assert res.passed
    assert res.violations == ()
    assert res.leak_horizon is None
    assert len(res.cutoffs) == 10
    assert "No look-ahead" in res.summary()


def test_expanding_zscore_passes(prices):
    def expanding_z(p):
        r = np.diff(np.log(p), prepend=np.nan)
        out = np.full_like(r, np.nan)
        for t in range(30, r.size):
            hist = r[1 : t + 1]
            out[t] = (r[t] - hist.mean()) / hist.std()
        return out

    assert future_perturbation_test(expanding_z, prices, n_cutoffs=5).passed


# -------------------------------------------------------------- leaky signals


def test_shift_minus_one_is_caught_with_horizon_one(prices):
    def peeks_tomorrow(p):
        r = np.diff(np.log(p), append=np.nan)  # r[t] = return from t to t+1
        return np.sign(r)

    res = future_perturbation_test(peeks_tomorrow, prices)
    assert not res.passed
    assert len(res.violations) == len(res.cutoffs)
    assert res.leak_horizon == 1
    v = res.violations[0]
    assert v.first_changed == v.cutoff and v.n_changed == 1
    assert "LOOK-AHEAD DETECTED" in res.summary()


def test_full_sample_normalisation_is_caught(prices):
    def full_sample_z(p):
        return (p - p.mean()) / p.std()

    res = future_perturbation_test(full_sample_z, prices)
    assert not res.passed
    assert res.violations[0].first_changed == 0  # every past value moved


def test_centred_window_is_caught_with_its_half_width():
    rng = np.random.default_rng(1)
    x = rng.normal(size=400)

    def centred_mean(v, w=11):
        out = np.full(v.size, np.nan)
        h = w // 2
        for t in range(h, v.size - h):
            out[t] = v[t - h : t + h + 1].mean()
        return out

    res = future_perturbation_test(centred_mean, np.exp(x))
    assert not res.passed
    assert res.leak_horizon == 5


def test_two_dimensional_inputs_and_outputs():
    rng = np.random.default_rng(2)
    px = np.exp(np.cumsum(rng.normal(0, 0.01, size=(300, 4)), axis=0))

    def cross_sectional_rank(p):  # causal, row-wise
        r = np.diff(np.log(p), axis=0, prepend=np.nan)
        return np.argsort(np.argsort(np.nan_to_num(r), axis=1), axis=1).astype(float)

    def demeaned_by_full_history(p):  # leaky: column means over all rows
        return p - p.mean(axis=0)

    assert future_perturbation_test(cross_sectional_rank, px).passed
    assert not future_perturbation_test(demeaned_by_full_history, px).passed


# --------------------------------------------------------------------- pandas


def test_pandas_rolling_windows():
    pd = pytest.importorskip("pandas")
    rng = np.random.default_rng(3)
    idx = pd.date_range("2020-01-01", periods=400, freq="B")
    s = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.01, 400))), index=idx)

    assert future_perturbation_test(lambda p: p.rolling(20).mean(), s).passed
    res = future_perturbation_test(lambda p: p.rolling(21, center=True).mean(), s)
    assert not res.passed and res.leak_horizon == 10
    assert not future_perturbation_test(lambda p: p.pct_change().shift(-1), s).passed


def test_pandas_dataframe_with_bfill_leak():
    pd = pytest.importorskip("pandas")
    rng = np.random.default_rng(4)
    df = pd.DataFrame(
        {"close": np.exp(np.cumsum(rng.normal(0, 0.01, 300))), "volume": rng.integers(1, 9, 300)}
    )

    def causal(d):
        return (d["close"] / d["close"].rolling(10).mean()).fillna(0.0)

    def leaky(d):
        # warm-up NaNs back-filled with the first *future* valid value
        return (d["close"] / d["close"].rolling(10).mean()).bfill()

    assert future_perturbation_test(causal, df, cutoffs=[3, 50, 200]).passed
    res = future_perturbation_test(leaky, df, cutoffs=[3, 50, 200])
    assert not res.passed
    assert [v.cutoff for v in res.violations] == [3]


# ----------------------------------------------------------------- validation


def test_non_deterministic_signal_is_rejected(prices):
    rng = np.random.default_rng()
    with pytest.raises(ValueError, match="not deterministic"):
        future_perturbation_test(lambda p: p * rng.normal(size=p.size), prices)


def test_wrong_signal_length_is_rejected(prices):
    with pytest.raises(ValueError, match="one value"):
        future_perturbation_test(lambda p: p[1:], prices)


@pytest.mark.parametrize(
    "kwargs,match",
    [
        ({"cutoffs": [-1]}, "cut-offs"),
        ({"cutoffs": [499]}, "cut-offs"),
        ({"n_trials": 0}, "n_trials"),
        ({"min_history": 499}, "min_history"),
    ],
)
def test_argument_validation(prices, kwargs, match):
    with pytest.raises(ValueError, match=match):
        future_perturbation_test(momentum_signal, prices, **kwargs)


def test_data_validation():
    with pytest.raises(ValueError, match="3 rows"):
        future_perturbation_test(lambda x: x, np.ones(2))
    with pytest.raises(ValueError, match="1-D or 2-D"):
        future_perturbation_test(lambda x: x, np.ones((5, 2, 2)))


def test_seed_makes_results_reproducible(prices):
    def full_sample_z(p):
        return (p - p.mean()) / p.std()

    a = future_perturbation_test(full_sample_z, prices, seed=42)
    b = future_perturbation_test(full_sample_z, prices, seed=42)
    assert a == b
