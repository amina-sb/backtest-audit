import numpy as np
import pandas as pd
import pytest

from backtest_audit.costs import turnover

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
