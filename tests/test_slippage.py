from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from backtest_audit.costs import cost_sensitivity, turnover
from backtest_audit.slippage import SlippageModel, capacity_curve, capacity_uncertainty

# ------------------------------------------------------------- linear terms


def test_fixed_cost_is_turnover_times_bps():
    w = np.array([1.0, 1.0, -1.0, 0.0])
    model = SlippageModel(fixed_bps=5.0)
    np.testing.assert_allclose(model.cost(w), turnover(w) * 5e-4)


def test_spread_charges_half_the_quoted_spread():
    w = np.array([[0.5, 0.5], [0.5, -0.5]])
    model = SlippageModel(spread=[0.002, 0.0004])
    # bar 0: buy 0.5 of each; bar 1: sell 1.0 of the second asset
    expected = [0.5 * 0.001 + 0.5 * 0.0002, 1.0 * 0.0002]
    np.testing.assert_allclose(model.cost(w), expected)


def test_linear_costs_do_not_depend_on_capital():
    w = np.array([1.0, 0.0, 1.0])
    model = SlippageModel(fixed_bps=1.0, spread=0.0004)
    np.testing.assert_allclose(model.cost(w, 1e3), model.cost(w, 1e9))


# ------------------------------------------------------------------- impact


def test_square_root_impact_by_hand():
    # Buy the full capital of 1m in an asset trading 100m a bar with 2% vol:
    # participation 1%, impact per unit 0.02 * sqrt(0.01) = 0.002.
    model = SlippageModel(volatility=0.02, dollar_volume=1e8)
    cost = model.cost(np.array([1.0, 1.0]), capital=1e6)
    np.testing.assert_allclose(cost, [0.002, 0.0])


def test_impact_cost_per_unit_capital_scales_with_power_of_capital():
    w = np.array([0.3, -0.2, 0.1, 0.4])
    sqrt_law = SlippageModel(volatility=0.01, dollar_volume=5e7)
    np.testing.assert_allclose(sqrt_law.cost(w, 4e6), 2.0 * sqrt_law.cost(w, 1e6))
    linear = SlippageModel(volatility=0.01, dollar_volume=5e7, impact_exponent=1.0)
    np.testing.assert_allclose(linear.cost(w, 4e6), 4.0 * linear.cost(w, 1e6))


def test_impact_coef_scales_impact_only():
    w = np.array([1.0, -1.0])
    base = SlippageModel(fixed_bps=1.0, volatility=0.02, dollar_volume=1e8)
    half = SlippageModel(fixed_bps=1.0, volatility=0.02, dollar_volume=1e8, impact_coef=0.5)
    fixed = SlippageModel(fixed_bps=1.0).cost(w)
    np.testing.assert_allclose(half.cost(w, 1e6) - fixed, 0.5 * (base.cost(w, 1e6) - fixed))


def test_per_bar_parameters_for_a_single_asset():
    w = np.array([1.0, 0.0, 1.0])
    adv = np.array([1e8, 1e8, 4e8])  # volume quadruples on the last bar
    cost = SlippageModel(volatility=0.02, dollar_volume=adv).cost(w, 1e6)
    np.testing.assert_allclose(cost, [0.002, 0.002, 0.001])


def test_panel_parameters_and_pandas_inputs():
    idx = pd.RangeIndex(3)
    w = pd.DataFrame({"a": [1.0, 1.0, 0.0], "b": [0.0, 0.5, 0.5]}, index=idx)
    vol = pd.DataFrame({"a": [0.02] * 3, "b": [0.04] * 3}, index=idx).to_numpy()
    adv = np.array([1e8, 2.5e7])
    cost = SlippageModel(volatility=vol, dollar_volume=adv).cost(w, 1e6)
    # bar 0: a buys 1.0 at 1% participation -> 0.02 * 0.1 = 0.002
    # bar 1: b buys 0.5 at 2% participation -> 0.5 * 0.04 * sqrt(0.02)
    # bar 2: a sells 1.0 -> 0.002
    np.testing.assert_allclose(cost, [0.002, 0.5 * 0.04 * np.sqrt(0.02), 0.002])


def test_missing_market_data_is_fine_where_nothing_trades():
    w = np.array([[1.0, 0.0], [1.0, 0.0]])
    adv = np.array([[1e8, np.nan], [np.nan, 0.0]])
    model = SlippageModel(volatility=0.02, dollar_volume=adv)
    np.testing.assert_allclose(model.cost(w, 1e6), [0.002, 0.0])


def test_missing_market_data_where_trading_is_an_error():
    w = np.array([0.0, 1.0])
    model = SlippageModel(volatility=0.02, dollar_volume=[1e8, np.nan])
    with pytest.raises(ValueError, match="dollar_volume.*bar 1"):
        model.cost(w, 1e6)


def test_participation():
    w = np.array([[0.5, 0.0], [0.5, -0.25]])
    model = SlippageModel(volatility=0.01, dollar_volume=[1e7, 5e6])
    np.testing.assert_allclose(model.participation(w, 1e6), [[0.05, 0.0], [0.0, 0.05]])


def test_initial_holdings_are_not_traded():
    w = np.array([1.0, 1.0])
    model = SlippageModel(fixed_bps=10.0, volatility=0.02, dollar_volume=1e8)
    np.testing.assert_allclose(model.cost(w, 1e6, initial=1.0), [0.0, 0.0])


# --------------------------------------------------------------- validation


@pytest.mark.parametrize(
    "kwargs",
    [
        {"fixed_bps": -1.0},
        {"spread": -0.001},
        {"volatility": 0.02},
        {"dollar_volume": 1e8},
        {"volatility": 0.02, "dollar_volume": 1e8, "impact_exponent": 0.0},
        {"volatility": 0.02, "dollar_volume": 1e8, "impact_exponent": 1.5},
        {"volatility": 0.02, "dollar_volume": 1e8, "impact_coef": -1.0},
    ],
)
def test_model_validation(kwargs):
    with pytest.raises(ValueError):
        SlippageModel(**kwargs)


def test_parameter_shape_mismatch():
    model = SlippageModel(spread=[0.001, 0.002, 0.003])
    with pytest.raises(ValueError, match="does not broadcast"):
        model.cost(np.zeros((5, 2)))


@pytest.mark.parametrize("capital", [0.0, -1.0, np.inf])
def test_capital_validation(capital):
    with pytest.raises(ValueError, match="capital"):
        SlippageModel().cost(np.ones(3), capital)


def test_participation_needs_volume():
    with pytest.raises(ValueError, match="dollar_volume"):
        SlippageModel(fixed_bps=1.0).participation(np.ones(3), 1e6)


# ----------------------------------------------------------- capacity curve


@pytest.fixture(scope="module")
def panel():
    """Three assets with a weak cross-sectional momentum edge and real volumes."""
    rng = np.random.default_rng(11)
    T, N = 2_500, 3
    vol = np.array([0.01, 0.015, 0.02])
    eps = rng.normal(0.0, 1.0, size=(T, N)) * vol
    r = np.empty_like(eps)
    r[0] = eps[0]
    for t in range(1, T):
        r[t] = 0.08 * r[t - 1] + eps[t]
    w = np.sign(r) / N
    adv = np.array([2e8, 5e7, 1e7]) * rng.lognormal(0.0, 0.3, size=(T, N))
    model = SlippageModel(fixed_bps=0.5, spread=0.0003, volatility=vol, dollar_volume=adv)
    return w, r, model


def _explicit(w, r, model, capital):
    """Reference: build the net return series bar by bar."""
    gross = (w[:-1] * r[1:]).sum(axis=1)
    net = gross - model.cost(w, capital)[:-1]
    return net.mean() / net.std(ddof=1), net.mean()


def test_capacity_sharpe_matches_explicit_net_returns(panel):
    w, r, model = panel
    capitals = [1e5, 1e7, 1e9]
    res = capacity_curve(w, r, model, capitals=capitals)
    for k, sr, mu in zip(capitals, res.sharpe, res.mean_return_annualized, strict=True):
        ref_sr, ref_mu = _explicit(w, r, model, k)
        assert sr == pytest.approx(ref_sr, rel=1e-9)
        assert mu == pytest.approx(ref_mu * 252, rel=1e-9)
    assert res.at(3e8) == pytest.approx(_explicit(w, r, model, 3e8)[0] * np.sqrt(252), rel=1e-9)


def test_net_sharpe_falls_with_capital(panel):
    w, r, model = panel
    res = capacity_curve(w, r, model, capitals=np.geomspace(1e4, 1e10, 13))
    assert np.all(np.diff(res.sharpe) < 0)
    assert np.all(np.diff(res.cost_annualized) > 0)
    assert res.sharpe_annualized[0] < res.gross_sharpe_annualized


def test_break_even_capital_has_zero_mean_net_return(panel):
    w, r, model = panel
    res = capacity_curve(w, r, model, capitals=[1e6])
    k = res.break_even_capital
    assert 0 < k < np.inf
    assert _explicit(w, r, model, k)[1] == pytest.approx(0.0, abs=1e-12)
    assert _explicit(w, r, model, 0.9 * k)[1] > 0


@pytest.mark.parametrize("beta", [0.5, 1.0])
def test_profit_maximizing_capital(panel, beta):
    w, r, model = panel
    model = SlippageModel(
        fixed_bps=model.fixed_bps,
        spread=model.spread,
        volatility=model.volatility,
        dollar_volume=model.dollar_volume,
        impact_exponent=beta,
    )
    res = capacity_curve(w, r, model, capitals=[1e6])
    k = res.profit_maximizing_capital
    assert k == pytest.approx(res.break_even_capital * (1 + beta) ** (-1 / beta))
    pnl = [c * _explicit(w, r, model, c)[1] for c in (0.95 * k, k, 1.05 * k)]
    assert pnl[1] > pnl[0] and pnl[1] > pnl[2]


def test_profit_maximizing_capital_without_impact(panel):
    w, r, _ = panel
    assert capacity_curve(w, r, SlippageModel(), capitals=[1e6]).profit_maximizing_capital == np.inf


@pytest.mark.parametrize("target", [1.0, 0.5, 0.0, -0.5])
def test_capacity_at_target_sharpe(panel, target):
    w, r, model = panel
    res = capacity_curve(w, r, model, capitals=[1e6])
    k = res.capacity(target)
    assert 0 < k < np.inf
    assert res.at(k) == pytest.approx(target, abs=1e-9)
    assert res.at(0.99 * k) > target


def test_capacity_at_zero_sharpe_is_break_even(panel):
    w, r, model = panel
    res = capacity_curve(w, r, model, capitals=[1e6])
    assert res.capacity(0.0) == pytest.approx(res.break_even_capital, rel=1e-9)


def test_capacity_above_the_small_size_sharpe_is_zero(panel):
    w, r, model = panel
    res = capacity_curve(w, r, model, capitals=[1e6])
    assert res.capacity(res.gross_sharpe_annualized + 1.0) == 0.0


def test_without_impact_matches_cost_sensitivity(panel):
    w, r, _ = panel
    res = capacity_curve(w, r, SlippageModel(fixed_bps=3.0), capitals=[1e3, 1e9])
    expected = cost_sensitivity(w, r, costs_bps=[3.0]).sharpe[0]
    np.testing.assert_allclose(res.sharpe, expected, rtol=1e-12)
    assert res.break_even_capital == np.inf
    assert res.capacity(0.5) == np.inf
    assert np.all(np.isnan(res.max_participation))


def test_linear_cost_above_break_even_gives_zero_capacity(panel):
    w, r, _ = panel
    res = capacity_curve(w, r, SlippageModel(fixed_bps=500.0), capitals=[1e6])
    assert res.break_even_capital == 0.0
    assert res.capacity(0.0) == 0.0


def test_max_participation_scales_with_capital(panel):
    w, r, model = panel
    res = capacity_curve(w, r, model, capitals=[1e6, 1e8])
    peak = model.participation(w, 1e6)[:-1].max()
    np.testing.assert_allclose(res.max_participation, [peak, 100 * peak])


def test_capacity_summary_lists_every_capital(panel):
    w, r, model = panel
    res = capacity_curve(w, r, model, capitals=[1e6, 1e8])
    text = res.summary()
    assert "break-even capital" in text
    assert "1,000,000" in text and "100,000,000" in text


def _with_coef(model, coef, beta=None):
    return SlippageModel(
        fixed_bps=model.fixed_bps,
        spread=model.spread,
        volatility=model.volatility,
        dollar_volume=model.dollar_volume,
        impact_coef=coef,
        impact_exponent=model.impact_exponent if beta is None else beta,
    )


@pytest.mark.parametrize("beta", [0.5, 1.0])
@pytest.mark.parametrize("coef", [0.5, 1.5])
def test_with_impact_coef_matches_a_recomputed_curve(panel, coef, beta):
    w, r, model = panel
    capitals = [1e5, 1e7, 1e9]
    base = capacity_curve(w, r, _with_coef(model, 1.0, beta), capitals=capitals)
    ref = capacity_curve(w, r, _with_coef(model, coef, beta), capitals=capitals)
    res = base.with_impact_coef(coef)
    assert res.impact_coef == coef
    for name in ("sharpe", "mean_return_annualized", "cost_annualized"):
        np.testing.assert_allclose(getattr(res, name), getattr(ref, name), rtol=1e-12)
    np.testing.assert_array_equal(res.max_participation, base.max_participation)
    assert res.break_even_capital == pytest.approx(ref.break_even_capital, rel=1e-12)
    assert res.capacity(0.5) == pytest.approx(ref.capacity(0.5), rel=1e-9)
    assert res.at(3e8) == pytest.approx(ref.at(3e8), rel=1e-12)


@pytest.mark.parametrize("beta", [0.5, 1.0])
def test_capacity_scales_with_a_power_of_the_impact_coef(panel, beta):
    w, r, model = panel
    base = capacity_curve(w, r, _with_coef(model, 1.0, beta), capitals=[1e6])
    for coef in (0.5, 1.5):
        res = base.with_impact_coef(coef)
        factor = coef ** (-1.0 / beta)
        assert res.break_even_capital == pytest.approx(base.break_even_capital * factor)
        assert res.profit_maximizing_capital == pytest.approx(
            base.profit_maximizing_capital * factor
        )
        assert res.capacity(0.5) == pytest.approx(base.capacity(0.5) * factor, rel=1e-9)


def test_with_impact_coef_round_trips(panel):
    w, r, model = panel
    base = capacity_curve(w, r, model, capitals=[1e6, 1e8])
    back = base.with_impact_coef(0.3).with_impact_coef(model.impact_coef)
    np.testing.assert_allclose(back.sharpe, base.sharpe, rtol=1e-12)


def test_with_impact_coef_needs_an_impact_term(panel):
    w, r, model = panel
    for no_impact in (SlippageModel(fixed_bps=1.0), _with_coef(model, 0.0)):
        res = capacity_curve(w, r, no_impact, capitals=[1e6])
        assert res.impact_coef == 0.0
        with pytest.raises(ValueError, match="without an impact term"):
            res.with_impact_coef(1.0)
    res = capacity_curve(w, r, model, capitals=[1e6])
    for bad in (0.0, -1.0, np.inf, np.nan):
        with pytest.raises(ValueError, match="positive number"):
            res.with_impact_coef(bad)


def test_impact_sensitivity_rows_are_rescaled_curves(panel):
    w, r, model = panel
    base = capacity_curve(w, r, model, capitals=[1e6])
    res = base.impact_sensitivity((1.5, 0.5, 1.0), capital=3e7, target_sharpe=0.5)
    np.testing.assert_array_equal(res.impact_coefs, [0.5, 1.0, 1.5])
    for i, coef in enumerate(res.impact_coefs):
        ref = base.with_impact_coef(coef)
        assert res.break_even_capital[i] == ref.break_even_capital
        assert res.profit_maximizing_capital[i] == ref.profit_maximizing_capital
        assert res.capacity[i] == ref.capacity(0.5)
        assert res.sharpe_annualized[i] == ref.at(3e7)
    assert res.break_even_capital[1] == pytest.approx(base.break_even_capital, rel=1e-12)
    # square-root law: capacity runs from 1/2.25 to 4 times the Y = 1 value
    np.testing.assert_allclose(
        res.break_even_capital / res.break_even_capital[1], [4.0, 1.0, 1 / 2.25], rtol=1e-12
    )
    assert np.all(np.diff(res.sharpe_annualized) < 0)


def test_impact_sensitivity_without_capital_or_target(panel):
    w, r, model = panel
    res = capacity_curve(w, r, model, capitals=[1e6]).impact_sensitivity()
    np.testing.assert_array_equal(res.impact_coefs, [0.5, 0.75, 1.0, 1.25, 1.5])
    assert np.all(np.isnan(res.capacity)) and np.all(np.isnan(res.sharpe_annualized))
    text = res.summary()
    assert "Y ** -2" in text and "capacity at" not in text and "Sharpe at" not in text
    assert len(text.splitlines()) == 2 + 5


def test_impact_sensitivity_summary_columns(panel):
    w, r, model = panel
    res = capacity_curve(w, r, model, capitals=[1e6]).impact_sensitivity(
        (0.5, 1.5), capital=3e7, target_sharpe=0.5
    )
    head = res.summary().splitlines()[1]
    assert "capacity at SR 0.50" in head and "Sharpe at 30,000,000" in head
    widths = {len(line) for line in res.summary().splitlines()[1:]}
    assert len(widths) == 1


@pytest.mark.parametrize(
    "kwargs",
    [
        {"impact_coefs": []},
        {"impact_coefs": [0.0, 1.0]},
        {"impact_coefs": [[1.0]]},
        {"capital": 0.0},
    ],
)
def test_impact_sensitivity_validation(panel, kwargs):
    w, r, model = panel
    with pytest.raises(ValueError):
        capacity_curve(w, r, model, capitals=[1e6]).impact_sensitivity(**kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"capitals": []},
        {"capitals": [0.0]},
        {"capitals": [[1e6]]},
        {"capitals": [1e6], "periods_per_year": 0},
    ],
)
def test_capacity_validation(panel, kwargs):
    w, r, model = panel
    with pytest.raises(ValueError):
        capacity_curve(w, r, model, **kwargs)


def test_capacity_shape_mismatch(panel):
    w, r, model = panel
    with pytest.raises(ValueError, match="same shape"):
        capacity_curve(w, r[:, :2], model, capitals=[1e6])


@pytest.mark.parametrize("seed", range(40))
def test_capacity_is_the_first_crossing_on_random_strategies(seed):
    rng = np.random.default_rng(seed)
    T = 400
    r = rng.normal(0.0005, 0.01, size=T)
    w = np.clip(rng.normal(0.5, 0.5, size=T), -1.0, 1.0)
    model = SlippageModel(
        fixed_bps=rng.uniform(0.0, 2.0),
        volatility=0.01,
        dollar_volume=rng.lognormal(17.0, 1.0, size=T),
    )
    res = capacity_curve(w, r, model, capitals=[1e6])
    for target in (-0.5, 0.3, 1.0):
        k = res.capacity(target)
        if k == 0.0:
            assert res.at(1e-3) <= target
        elif np.isfinite(k):
            assert res.at(k) == pytest.approx(target, abs=1e-7)
            grid = np.geomspace(1e-3, 0.999 * k, 200)
            assert all(res.at(c) > target for c in grid)


def test_capacity_ignores_nan_returns_of_unheld_assets():
    rng = np.random.default_rng(4)
    r = rng.normal(0.0005, 0.01, size=(400, 2))
    r[300:, 1] = np.nan
    w = np.full((400, 2), 0.5)
    w[299:] = [1.0, 0.0]
    model = SlippageModel(spread=2e-4, volatility=0.01, dollar_volume=1e8)
    res = capacity_curve(w, r, model, capitals=[1e6, 1e8])
    ref = capacity_curve(w, np.nan_to_num(r), model, capitals=[1e6, 1e8])
    np.testing.assert_array_equal(res.sharpe, ref.sharpe)
    w[299, 1] = 0.5
    with pytest.raises(ValueError, match="NaN at bar 300, asset 1"):
        capacity_curve(w, r, model, capitals=[1e6])


# --------------------------------------------------------- transient impact


def _transient(half_life, **kwargs):
    return SlippageModel(volatility=0.02, dollar_volume=1e8, impact_half_life=half_life, **kwargs)


def test_transient_impact_by_hand():
    # Each trade is 1% of volume and moves the price by 0.002; with a half-life
    # of one bar half of the displacement is left at the next bar.
    cost = _transient(1.0).cost(np.array([1.0, 2.0, 1.0]), capital=1e6)
    # bar 1 buys into 0.001 left by bar 0; bar 2 sells into 0.5 * (0.001 + 0.002)
    np.testing.assert_allclose(cost, [0.002, 0.002 + 0.001, 0.002 - 0.0015])


def test_decay_from_half_life():
    assert _transient(1.0).decay == 0.5
    assert _transient(3.0).decay ** 3 == pytest.approx(0.5)
    assert SlippageModel(volatility=0.02, dollar_volume=1e8).decay == 0.0


def test_short_half_life_is_the_one_bar_model():
    rng = np.random.default_rng(4)
    w = rng.normal(0.0, 0.3, size=(50, 3))
    one_bar = SlippageModel(volatility=0.02, dollar_volume=1e8)
    np.testing.assert_allclose(_transient(1e-3).cost(w, 1e7), one_bar.cost(w, 1e7), rtol=1e-12)


def test_trading_with_the_last_trades_costs_more_than_against_them():
    building = np.cumsum(np.full(20, 0.1))  # buys 0.1 on every bar
    flipping = 0.1 * ((np.arange(20) + 1) % 2)  # buys and sells 0.1 in turn
    one_bar = SlippageModel(volatility=0.02, dollar_volume=1e8)
    for w in (building, flipping):
        np.testing.assert_allclose(one_bar.cost(w, 1e7).sum(), 20 * one_bar.cost(w, 1e7)[0])
    model = _transient(2.0)
    assert model.cost(building, 1e7).sum() > one_bar.cost(building, 1e7).sum()
    assert model.cost(flipping, 1e7).sum() < one_bar.cost(flipping, 1e7).sum()


def test_steady_buying_converges_to_the_geometric_sum():
    # The displacement left before each buy tends to rho / (1 - rho) shifts.
    model = _transient(2.0)
    cost = model.cost(np.cumsum(np.full(200, 0.1)), 1e7)
    rho = model.decay
    np.testing.assert_allclose(cost[-1], cost[0] * (1.0 + rho / (1.0 - rho)))


def test_linear_transient_impact_is_a_positive_quadratic_form():
    # With linear impact and constant sigma and V the total impact cost of
    # trades x is lam * (x'x / 2 + x'Gx / 2) with G[t, s] = rho ** |t - s|, a
    # positive-definite kernel: no sequence of trades earns from its impact.
    rng = np.random.default_rng(9)
    model = _transient(4.0, impact_exponent=1.0)
    rho = model.decay
    lags = np.abs(np.subtract.outer(np.arange(40), np.arange(40)))
    for _ in range(20):
        x = rng.normal(0.0, 0.2, size=40)
        lam = 0.02 * 1e7 / 1e8
        total = model.cost(np.cumsum(x), 1e7).sum()
        assert total == pytest.approx(lam * 0.5 * (x @ x + x @ rho**lags @ x), rel=1e-12)
        assert total > 0


def test_transient_impact_does_not_cross_assets():
    w = np.array([[0.5, 0.0], [0.5, 0.5], [0.5, 1.0]])
    both = _transient(1.0).cost(w, 1e6)
    each = sum(_transient(1.0).cost(w[:, i], 1e6) for i in range(2))
    np.testing.assert_allclose(both, each)


@pytest.mark.parametrize("decay", [{}, {"impact_half_life": 2.0}, {"impact_decay_exponent": 0.5}])
def test_impact_per_asset_is_each_asset_traded_alone(decay):
    rng = np.random.default_rng(8)
    w = rng.normal(0.0, 0.3, size=(60, 3))
    vol = np.array([0.01, 0.02, 0.03])
    adv = rng.lognormal(18.0, 0.5, size=(60, 3))
    model = SlippageModel(spread=2e-4, volatility=vol, dollar_volume=adv, **decay)
    linear, per_asset = model._asset_components(w)
    assert per_asset.shape == (60, 3)
    np.testing.assert_allclose(model._components(w)[1], per_asset.sum(axis=1))
    for i in range(3):
        alone = replace(model, volatility=vol[i], dollar_volume=adv[:, i], spread=0.0)
        np.testing.assert_allclose(alone._components(w[:, i])[1], per_asset[:, i], rtol=1e-12)


def test_transient_impact_still_scales_with_a_power_of_capital():
    w = np.array([0.3, 0.5, 0.1, -0.4, -0.4, 0.2])
    model = _transient(3.0)
    np.testing.assert_allclose(model.cost(w, 4e6), 2.0 * model.cost(w, 1e6))


def test_capacity_with_transient_impact_matches_explicit_net_returns(panel):
    w, r, one_bar = panel
    model = replace(one_bar, impact_half_life=2.0)
    capitals = [1e5, 1e7, 1e9]
    res = capacity_curve(w, r, model, capitals=capitals)
    for k, sr in zip(capitals, res.sharpe, strict=True):
        assert sr == pytest.approx(_explicit(w, r, model, k)[0], rel=1e-9)
    # the momentum signal flips often, so decaying impact is partly recovered
    assert (
        res.break_even_capital > capacity_curve(w, r, one_bar, capitals=capitals).break_even_capital
    )


@pytest.mark.parametrize("half_life", [0.0, -1.0, np.inf, np.nan])
def test_half_life_validation(half_life):
    with pytest.raises(ValueError, match="impact_half_life"):
        _transient(half_life)


def test_impact_that_pays_on_average_has_no_break_even():
    # With concave impact and slow decay, small sells followed by one large
    # buy earn more from the decaying displacement than they pay (Gatheral
    # 2010). Repeated, the impact term is negative on average.
    model = _transient(20.0, impact_exponent=0.3)
    cycle = np.r_[np.cumsum(np.r_[np.full(20, -0.05), 1.0]), np.zeros(200)]  # then flat
    w = np.tile(cycle, 10)
    _, impact = model._components(w)
    assert impact[:-1].mean() < 0
    r = np.r_[0.0, 1e-4 * np.sign(w[:-1])]  # a small gross edge on every held bar
    res = capacity_curve(w, r, model, capitals=[1e6])
    assert res.break_even_capital == np.inf
    assert res.profit_maximizing_capital == np.inf


def test_capacity_curve_records_the_half_life(panel):
    w, r, one_bar = panel
    capitals = [1e6, 1e8]
    assert capacity_curve(w, r, one_bar, capitals=capitals).impact_half_life is None
    res = capacity_curve(w, r, replace(one_bar, impact_half_life=5.0), capitals=capitals)
    assert res.impact_half_life == 5.0
    assert res.with_impact_coef(0.5).impact_half_life == 5.0
    assert "half-life 5 bars" in res.summary()
    # without an impact term the half-life has nothing to act on
    linear = SlippageModel(fixed_bps=1.0, impact_half_life=5.0)
    assert capacity_curve(w, r, linear, capitals=capitals).impact_half_life is None


def test_impact_model_description(panel):
    w, r, one_bar = panel
    capitals = [1e6]
    assert capacity_curve(w, r, one_bar, capitals=capitals).impact_model == (
        f"square-root impact, Y = {one_bar.impact_coef:g}, gone by the next bar"
    )
    linear = replace(one_bar, impact_exponent=1.0, impact_coef=0.8, impact_half_life=2.5)
    assert capacity_curve(w, r, linear, capitals=capitals).impact_model == (
        "linear impact, Y = 0.8, half-life 2.5 bars"
    )
    no_impact = SlippageModel(fixed_bps=2.0)
    assert capacity_curve(w, r, no_impact, capitals=capitals).impact_model == "no market impact"


def test_capacity_curve_to_dict(panel):
    w, r, one_bar = panel
    res = capacity_curve(w, r, replace(one_bar, impact_half_life=3.0), capitals=[1e6, 1e8])
    d = res.to_dict()
    assert d["capitals"] == [1e6, 1e8]
    assert d["sharpe_annualized"] == pytest.approx(res.sharpe_annualized.tolist())
    assert d["profit_maximizing_capital"] == pytest.approx(res.profit_maximizing_capital)
    assert d["impact_half_life"] == 3.0
    assert d["impact_exponent"] == 0.5
    assert all(isinstance(v, list) for k, v in d.items() if k in ("capitals", "cost_annualized"))


# ------------------------------------------------------- power-law impact


def _power(gamma, **kwargs):
    return SlippageModel(volatility=0.02, dollar_volume=1e8, impact_decay_exponent=gamma, **kwargs)


def test_power_law_impact_by_hand():
    # Shifts of 0.002 as in test_transient_impact_by_hand; with gamma = 1 a
    # half is left after one bar and a third after two.
    cost = _power(1.0).cost(np.array([1.0, 2.0, 1.0]), capital=1e6)
    np.testing.assert_allclose(cost, [0.002, 0.002 + 0.001, 0.002 - 0.001 - 0.002 / 3])


def test_power_law_matches_the_direct_sum():
    rng = np.random.default_rng(12)
    T, N = 300, 4
    w = np.cumsum(rng.normal(0.0, 0.05, size=(T, N)), axis=0)
    vol = rng.uniform(0.01, 0.03, size=(T, N))
    adv = rng.lognormal(np.log(1e8), 0.5, size=(T, N))
    model = SlippageModel(volatility=vol, dollar_volume=adv, impact_decay_exponent=0.6)
    dw = np.diff(np.vstack([np.zeros((1, N)), w]), axis=0)
    shift = np.sign(dw) * vol * (np.abs(dw) / adv) ** 0.5
    lags = np.subtract.outer(np.arange(T), np.arange(T))
    kernel = np.where(lags > 0, (1.0 + np.maximum(lags, 0)) ** -0.6, 0.0)
    expected = (np.abs(dw) * np.abs(shift) + dw * (kernel @ shift)).sum(axis=1)
    np.testing.assert_allclose(model.cost(w, 1.0), expected, rtol=1e-10, atol=1e-18)


def test_steep_power_law_is_the_one_bar_model():
    rng = np.random.default_rng(4)
    w = rng.normal(0.0, 0.3, size=(50, 3))
    one_bar = SlippageModel(volatility=0.02, dollar_volume=1e8)
    np.testing.assert_allclose(_power(200.0).cost(w, 1e7), one_bar.cost(w, 1e7), rtol=1e-12)


def test_linear_power_law_impact_is_a_positive_quadratic_form():
    # (1 + lag) ** -gamma is convex and decreasing to zero, so the Toeplitz
    # matrix it generates is positive definite (Polya): with linear impact no
    # sequence of trades earns from its impact.
    rng = np.random.default_rng(10)
    model = _power(0.4, impact_exponent=1.0)
    lags = np.abs(np.subtract.outer(np.arange(60), np.arange(60)))
    G = (1.0 + lags) ** -0.4
    lam = 0.02 * 1e7 / 1e8
    for _ in range(20):
        x = rng.normal(0.0, 0.2, size=60)
        total = model.cost(np.cumsum(x), 1e7).sum()
        assert total == pytest.approx(lam * 0.5 * (x @ x + x @ G @ x), rel=1e-10)
        assert total > 0


def test_power_law_has_a_longer_tail_than_the_exponential():
    # Same share left after one bar, but 21 bars later the power law keeps
    # 22 ** -1 = 4.5% of the displacement against 2 ** -21 for the exponential.
    sell_late = np.r_[np.ones(21), 0.0]
    exp_cost = _transient(1.0).cost(sell_late, 1e6)[-1]
    pow_cost = _power(1.0).cost(sell_late, 1e6)[-1]
    shift = 0.002
    assert exp_cost == pytest.approx(shift - shift * 2.0**-21, rel=1e-9)
    assert pow_cost == pytest.approx(shift - shift / 22.0, rel=1e-9)


def test_power_law_impact_scales_with_a_power_of_capital():
    w = np.array([0.3, 0.5, 0.1, -0.4, -0.4, 0.2])
    np.testing.assert_allclose(_power(0.5).cost(w, 4e6), 2.0 * _power(0.5).cost(w, 1e6))


def test_capacity_with_power_law_impact_matches_explicit_net_returns(panel):
    w, r, one_bar = panel
    model = replace(one_bar, impact_decay_exponent=0.5)
    capitals = [1e5, 1e7, 1e9]
    res = capacity_curve(w, r, model, capitals=capitals)
    for k, sr in zip(capitals, res.sharpe, strict=True):
        assert sr == pytest.approx(_explicit(w, r, model, k)[0], rel=1e-9)


@pytest.mark.parametrize("gamma", [0.0, -0.5, np.inf, np.nan])
def test_decay_exponent_validation(gamma):
    with pytest.raises(ValueError, match="impact_decay_exponent"):
        _power(gamma)


def test_half_life_and_decay_exponent_are_exclusive():
    with pytest.raises(ValueError, match="not both"):
        _power(0.5, impact_half_life=3.0)


def test_capacity_curve_records_the_decay_exponent(panel):
    w, r, one_bar = panel
    res = capacity_curve(w, r, replace(one_bar, impact_decay_exponent=0.7), capitals=[1e6])
    assert res.impact_decay_exponent == 0.7
    assert res.impact_half_life is None
    assert res.with_impact_coef(2.0).impact_decay_exponent == 0.7
    assert res.impact_model.endswith("decaying like (1 + lag) ** -0.7")
    assert res.to_dict()["impact_decay_exponent"] == 0.7
    assert capacity_curve(w, r, one_bar, capitals=[1e6]).to_dict()["impact_decay_exponent"] is None


# ---------------------------------------------- capacity under per-asset errors


def _rerun(w, r, model, e, f, capital, target):
    """Reference: the model with each asset's market data scaled, run in full."""
    scaled = replace(
        model,
        volatility=np.asarray(model.volatility) * e,
        dollar_volume=np.asarray(model.dollar_volume) * f,
    )
    curve = capacity_curve(w, r, scaled, capitals=[capital])
    return curve.break_even_capital, curve.capacity(target), curve.sharpe_annualized[0]


@pytest.mark.parametrize("decay", [{}, {"impact_half_life": 3.0}, {"impact_decay_exponent": 0.5}])
def test_each_draw_is_a_rerun_with_scaled_market_data(panel, decay):
    w, r, model = panel
    model = replace(model, **decay)
    res = capacity_uncertainty(
        w,
        r,
        model,
        volatility_error=0.3,
        volume_error=0.5,
        n_draws=20,
        seed=3,
        capital=1e5,
        target_sharpe=0.5,
    )
    for j in (0, 7, 19):
        e, f = res.volatility_scale[j], res.volume_scale[j]
        be, cap, sr = _rerun(w, r, model, e, f, 1e5, 0.5)
        assert res.break_even_capital[j] == pytest.approx(be, rel=1e-9)
        assert res.capacity[j] == pytest.approx(cap, rel=1e-7)
        assert res.sharpe_annualized[j] == pytest.approx(sr, rel=1e-9)


def test_more_assets_than_bars_uses_the_same_moments():
    rng = np.random.default_rng(5)
    T, N = 40, 60
    r = rng.normal(0.0, 0.01, size=(T, N))
    w = np.vstack([np.zeros((1, N)), np.sign(r[:-1])]) / N + 0.01
    model = SlippageModel(volatility=0.01, dollar_volume=rng.lognormal(17.0, 0.5, size=N))
    res = capacity_uncertainty(
        w, r, model, volatility_error=0.2, volume_error=0.2, n_draws=5, seed=1, capital=1e6
    )
    for j in range(5):
        _, _, sr = _rerun(w, r, model, res.volatility_scale[j], res.volume_scale[j], 1e6, 0.0)
        assert res.sharpe_annualized[j] == pytest.approx(sr, rel=1e-9)


@pytest.mark.parametrize("beta", [0.5, 1.0])
def test_one_asset_break_even_moves_by_the_factor(panel, beta):
    w, r, model = panel
    model = replace(model, volatility=0.015, dollar_volume=5e7, impact_exponent=beta)
    res = capacity_uncertainty(
        w[:, 0], r[:, 0], model, volatility_error=0.3, volume_error=0.4, n_draws=50, seed=2
    )
    c = res.impact_scale[:, 0]
    np.testing.assert_allclose(
        res.break_even_capital, res.nominal_break_even_capital * c ** (-1.0 / beta), rtol=1e-10
    )
    assert res.effective_assets == pytest.approx(1.0)


def test_zero_error_is_the_nominal_curve(panel):
    w, r, model = panel
    res = capacity_uncertainty(w, r, model, n_draws=3, capital=1e5, target_sharpe=0.5)
    curve = capacity_curve(w, r, model, capitals=[1e5])
    np.testing.assert_allclose(res.break_even_capital, curve.break_even_capital, rtol=1e-12)
    np.testing.assert_allclose(res.capacity, curve.capacity(0.5), rtol=1e-9)
    np.testing.assert_allclose(res.sharpe_annualized, curve.sharpe_annualized[0], rtol=1e-12)
    assert res.nominal_break_even_capital == pytest.approx(curve.break_even_capital, rel=1e-12)
    assert res.nominal_capacity == pytest.approx(curve.capacity(0.5), rel=1e-9)


def test_errors_are_mean_one_and_seeded(panel):
    w, r, model = panel
    a = capacity_uncertainty(w, r, model, volatility_error=0.4, volume_error=0.4, seed=9)
    b = capacity_uncertainty(w, r, model, volatility_error=0.4, volume_error=0.4, seed=9)
    np.testing.assert_array_equal(a.break_even_capital, b.break_even_capital)
    assert a.volatility_scale.mean() == pytest.approx(1.0, abs=0.02)
    assert a.volume_scale.mean() == pytest.approx(1.0, abs=0.02)
    assert np.log(a.volume_scale).std() == pytest.approx(0.4, rel=0.03)


def test_effective_assets_counts_equally_costly_assets():
    T, N = 300, 8
    rng = np.random.default_rng(1)
    r = rng.normal(0.0005, 0.01, size=(T, N))
    w = np.where(np.arange(T)[:, None] % 2 == 0, 0.1, -0.1) * np.ones((1, N))
    model = SlippageModel(volatility=0.01, dollar_volume=1e8)
    assert capacity_uncertainty(w, r, model, n_draws=2).effective_assets == pytest.approx(N)
    w[:, 4:] = 0.0
    assert capacity_uncertainty(w, r, model, n_draws=2).effective_assets == pytest.approx(4)


@pytest.mark.parametrize("beta", [0.5, 1.0])
def test_wide_universe_matches_the_approximation(beta):
    rng = np.random.default_rng(7)
    T, N = 500, 200
    r = rng.normal(0.0, 0.01, size=(T, N)) + 0.002 * np.sign(rng.normal(size=(1, N)))
    sign = np.sign(r.mean(axis=0))
    w = sign * np.where(np.arange(T)[:, None] % 2 == 0, 1.0, 0.6) / N
    model = SlippageModel(
        volatility=0.01, dollar_volume=rng.lognormal(18.0, 0.3, size=N), impact_exponent=beta
    )
    res = capacity_uncertainty(
        w, r, model, volatility_error=0.3, volume_error=0.5, n_draws=4_000, seed=4
    )
    center, log_sd = res.break_even_approximation()
    log_be = np.log(res.break_even_capital)
    assert np.exp(np.median(log_be)) == pytest.approx(center, rel=0.01)
    assert log_be.std() == pytest.approx(log_sd, rel=0.05)
    # volume errors with mean one still cost capacity: the median is below nominal
    assert center < res.nominal_break_even_capital


def test_interval_and_summary(panel):
    w, r, model = panel
    res = capacity_uncertainty(
        w, r, model, volume_error=0.5, n_draws=200, seed=0, capital=1e5, target_sharpe=0.5
    )
    iv = res.interval(0.8)
    assert set(iv) == {
        "break_even_capital",
        "profit_maximizing_capital",
        "capacity",
        "sharpe_annualized",
    }
    for key, (lo, hi) in iv.items():
        median = np.median(getattr(res, key))
        assert lo <= median <= hi
    text = res.summary(0.8)
    assert "80% interval" in text
    assert "capacity at SR 0.50" in text and "Sharpe at 100,000" in text
    assert set(capacity_uncertainty(w, r, model, n_draws=2).interval()) == {
        "break_even_capital",
        "profit_maximizing_capital",
    }


def test_capacity_uncertainty_to_dict(panel):
    w, r, model = panel
    res = capacity_uncertainty(
        w, r, model, volume_error=0.5, n_draws=200, seed=0, target_sharpe=0.5
    )
    d = res.to_dict()
    assert d["n_draws"] == 200 and d["volume_error"] == 0.5 and d["capital"] is None
    assert set(d) >= {"break_even_capital", "profit_maximizing_capital", "capacity"}
    assert "sharpe_annualized" not in d
    be = d["break_even_capital"]
    assert be["nominal"] == res.nominal_break_even_capital
    assert (be["lower"], be["upper"]) == res.interval()["break_even_capital"]
    assert be["lower"] <= be["median"] <= be["upper"]
    assert d["capacity"]["nominal"] == pytest.approx(res.nominal_capacity)


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"volatility_error": -0.1}, "volatility_error"),
        ({"volume_error": np.nan}, "volume_error"),
        ({"n_draws": 0}, "n_draws"),
        ({"n_draws": 2.5}, "n_draws"),
        ({"capital": 0.0}, "capital"),
        ({"target_sharpe": np.inf}, "target_sharpe"),
    ],
)
def test_capacity_uncertainty_validation(panel, kwargs, match):
    w, r, model = panel
    with pytest.raises(ValueError, match=match):
        capacity_uncertainty(w, r, model, **kwargs)


def test_capacity_uncertainty_needs_impact(panel):
    w, r, _ = panel
    with pytest.raises(ValueError, match="market impact"):
        capacity_uncertainty(w, r, SlippageModel(spread=2e-4), volume_error=0.3)
    with pytest.raises(ValueError, match="level"):
        capacity_uncertainty(w, r, panel[2], n_draws=2).interval(1.0)
