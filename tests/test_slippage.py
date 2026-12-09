import numpy as np
import pandas as pd
import pytest

from backtest_audit.costs import turnover
from backtest_audit.slippage import SlippageModel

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
