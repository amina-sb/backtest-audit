import numpy as np
import pandas as pd
import pytest

from backtest_audit.costs import cost_sensitivity, turnover

# ------------------------------------------------------------------ turnover


def test_turnover_counts_entry_and_both_legs_of_a_flip():
    w = np.array([1.0, 1.0, -1.0, -1.0, 0.0])
    np.testing.assert_allclose(turnover(w), [1.0, 0.0, 2.0, 0.0, 1.0])


def test_turnover_respects_initial_holdings():
    w = np.array([0.5, 0.5, 0.25])
    np.testing.assert_allclose(turnover(w, initial=0.5), [0.0, 0.0, 0.25])


def test_turnover_sums_across_assets():
    w = np.array([[0.5, 0.5], [0.5, -0.5], [0.0, 0.0]])
    np.testing.assert_allclose(turnover(w), [1.0, 1.0, 1.0])
    np.testing.assert_allclose(turnover(w, initial=[0.5, 0.5]), [0.0, 1.0, 1.0])


def test_turnover_treats_nan_as_flat_and_accepts_pandas():
    w = pd.DataFrame({"a": [np.nan, 1.0, 1.0], "b": [0.5, np.nan, 0.5]})
    np.testing.assert_allclose(turnover(w), [0.5, 1.5, 0.5])


def test_constant_positions_only_trade_once():
    w = np.full((100, 3), 1.0 / 3.0)
    to = turnover(w)
    assert to[0] == pytest.approx(1.0)
    assert np.all(to[1:] == 0.0)


@pytest.mark.parametrize(
    "bad, kwargs",
    [
        (np.zeros((3, 2, 2)), {}),
        (np.array([]), {}),
        (np.array([1.0, np.inf]), {}),
        (np.zeros((3, 2)), {"initial": [0.0, 0.0, 0.0]}),
    ],
)
def test_turnover_validation(bad, kwargs):
    with pytest.raises(ValueError):
        turnover(bad, **kwargs)


# ---------------------------------------------------------- cost sensitivity


def _net_sharpe(w, r, cost_bps):
    """Reference implementation: build the net return series explicitly."""
    w2, r2 = w.reshape(w.shape[0], -1), r.reshape(r.shape[0], -1)
    to = np.abs(np.diff(np.vstack([np.zeros((1, w2.shape[1])), w2]), axis=0)).sum(axis=1)
    net = (w2[:-1] * r2[1:]).sum(axis=1) - cost_bps * 1e-4 * to[:-1]
    return net.mean() / net.std(ddof=1), net.mean()


@pytest.fixture(scope="module")
def momentum():
    """Trend-following toy: AR(1) returns traded on the sign of the last return."""
    rng = np.random.default_rng(3)
    eps = rng.normal(0.0, 0.01, size=3_000)
    r = np.empty_like(eps)
    r[0] = eps[0]
    for t in range(1, r.size):
        r[t] = 0.1 * r[t - 1] + eps[t]
    return np.sign(r), r


def test_sharpe_matches_explicit_net_returns(momentum):
    w, r = momentum
    res = cost_sensitivity(w, r, costs_bps=[0.0, 3.0, 10.0])
    for c, sr in zip(res.costs_bps, res.sharpe, strict=True):
        assert sr == pytest.approx(_net_sharpe(w, r, c)[0], rel=1e-9)
    assert res.at(7.5) == pytest.approx(_net_sharpe(w, r, 7.5)[0] * np.sqrt(252), rel=1e-9)
    assert res.gross_sharpe_annualized == pytest.approx(res.sharpe_annualized[0])


def test_break_even_cost_zeroes_the_mean_net_return(momentum):
    w, r = momentum
    res = cost_sensitivity(w, r)
    assert 0.0 < res.break_even_bps < 50.0
    assert _net_sharpe(w, r, res.break_even_bps)[1] == pytest.approx(0.0, abs=1e-15)
    assert res.at(res.break_even_bps) == pytest.approx(0.0, abs=1e-9)
    # Sharpe falls monotonically with cost for this strategy
    assert np.all(np.diff(res.sharpe_annualized) < 0.0)
    assert res.mean_return_annualized[0] > 0.0 > res.mean_return_annualized[-1]


def test_multi_asset_matches_single_asset_sum():
    rng = np.random.default_rng(0)
    r = rng.normal(0.0005, 0.01, size=(500, 3))
    w = np.sign(rng.normal(size=(500, 3))) / 3.0
    res = cost_sensitivity(w, r, costs_bps=[0.0, 5.0])
    np.testing.assert_allclose(res.sharpe, [_net_sharpe(w, r, c)[0] for c in (0.0, 5.0)])
    assert res.mean_turnover == pytest.approx(turnover(w)[:-1].mean())


def test_holding_period_of_regular_rebalancing():
    # +1 for 10 bars, then -1 for 10 bars, ...: every position lives 10 bars.
    w = np.tile(np.repeat([1.0, -1.0], 10), 50)
    r = np.random.default_rng(1).normal(0.0, 0.01, size=w.size)
    res = cost_sensitivity(w, r)
    assert res.holding_period == pytest.approx(10.0, rel=0.01)
    assert res.annual_turnover == pytest.approx(252 * 2 / 10, rel=0.01)


def test_strategy_without_trades_and_without_edge():
    r = np.random.default_rng(2).normal(0.0, 0.01, size=200)
    flat = cost_sensitivity(np.zeros(200), r)
    assert flat.break_even_bps == np.inf and flat.holding_period == np.inf
    assert np.all(np.isnan(flat.sharpe))

    losing = cost_sensitivity(np.full(200, -1.0), np.abs(r))
    assert losing.break_even_bps == 0.0


def test_pandas_input_and_summary(momentum):
    w, r = momentum
    res = cost_sensitivity(pd.Series(w), pd.Series(r), periods_per_year=252)
    text = res.summary()
    assert "break-even cost" in text and "annual turnover" in text
    assert len(text.splitlines()) == 2 + res.costs_bps.size


def _delisted_panel(seed=0):
    """Three assets; asset 2 lists at bar 50 and delists after bar 199."""
    rng = np.random.default_rng(seed)
    r = rng.normal(0.0, 0.01, size=(300, 3))
    r[:50, 2] = np.nan
    r[200:, 2] = np.nan
    w = np.sign(rng.normal(size=(300, 3))) / 3
    w[:50, 2] = np.nan  # not listed yet: flat
    w[199:, 2] = 0.0  # closed at the last listed close
    return w, r


def test_unheld_nan_returns_contribute_nothing():
    w, r = _delisted_panel()
    res = cost_sensitivity(w, r, costs_bps=[0.0, 5.0])
    ref = cost_sensitivity(w, np.nan_to_num(r), costs_bps=[0.0, 5.0])
    np.testing.assert_array_equal(res.sharpe, ref.sharpe)
    assert res.break_even_bps == ref.break_even_bps


def test_nan_return_on_a_held_position_names_bar_and_asset():
    w, r = _delisted_panel()
    w[199, 2] = 1 / 3  # still holding into the first delisted bar
    with pytest.raises(ValueError, match="NaN at bar 200, asset 2"):
        cost_sensitivity(w, r)
    with pytest.raises(ValueError, match="NaN at bar 4,"):
        cost_sensitivity(np.ones(10), np.r_[np.zeros(4), np.nan, np.zeros(5)])


def test_nan_return_on_the_first_bar_is_never_earned():
    r = np.r_[np.nan, np.random.default_rng(1).normal(0.0, 0.01, size=50)]
    res = cost_sensitivity(np.ones(51), r, costs_bps=[0.0])
    assert np.isfinite(res.sharpe[0])


@pytest.mark.parametrize(
    "w, r, kwargs",
    [
        (np.zeros(10), np.zeros(9), {}),
        (np.ones(10), np.full(10, np.nan), {}),
        (np.zeros(10), np.full(10, np.inf), {}),
        (np.zeros(2), np.zeros(2), {}),
        (np.zeros(10), np.zeros(10), {"costs_bps": [-1.0]}),
        (np.zeros(10), np.zeros(10), {"costs_bps": []}),
        (np.zeros(10), np.zeros(10), {"periods_per_year": 0}),
    ],
)
def test_cost_sensitivity_validation(w, r, kwargs):
    with pytest.raises(ValueError):
        cost_sensitivity(w, r, **kwargs)
