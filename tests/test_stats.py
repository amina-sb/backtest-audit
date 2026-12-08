import numpy as np
import pytest
from scipy import stats as sps

from backtest_audit import (
    annualize_sharpe,
    deannualize_sharpe,
    return_moments,
    sharpe_ratio,
)
from backtest_audit.stats import as_returns


def test_sharpe_matches_manual_computation():
    r = np.array([0.01, -0.02, 0.03, 0.0, 0.015])
    expected = r.mean() / r.std(ddof=1)
    assert sharpe_ratio(r) == pytest.approx(expected)


def test_sharpe_subtracts_risk_free():
    r = np.array([0.01, 0.02, 0.03, 0.04])
    assert sharpe_ratio(r, risk_free=0.025) == pytest.approx(0.0, abs=1e-12)


def test_sharpe_zero_variance_is_nan():
    assert np.isnan(sharpe_ratio([0.01, 0.01, 0.01]))


def test_moments_match_scipy():
    rng = np.random.default_rng(0)
    r = rng.standard_t(df=5, size=2_000) * 0.01 + 0.0005
    m = return_moments(r)
    assert m.n_obs == 2_000
    assert m.skew == pytest.approx(sps.skew(r, bias=True))
    assert m.kurtosis == pytest.approx(sps.kurtosis(r, fisher=False, bias=True))
    assert m.sharpe == pytest.approx(sharpe_ratio(r))


def test_normal_moments_are_close_to_gaussian_values():
    rng = np.random.default_rng(1)
    m = return_moments(rng.normal(size=200_000))
    assert m.skew == pytest.approx(0.0, abs=0.03)
    assert m.kurtosis == pytest.approx(3.0, abs=0.05)


def test_annualization_round_trip():
    assert annualize_sharpe(0.1, 252) == pytest.approx(0.1 * np.sqrt(252))
    assert deannualize_sharpe(annualize_sharpe(0.07, 52), 52) == pytest.approx(0.07)
    with pytest.raises(ValueError):
        annualize_sharpe(1.0, 0)


@pytest.mark.parametrize(
    "bad",
    [[[0.1, 0.2], [0.3, 0.4]], [0.1], [0.1, np.nan, 0.2], [0.1, np.inf]],
)
def test_validation_rejects_bad_input(bad):
    with pytest.raises(ValueError):
        as_returns(bad)


def test_zero_variance_moments_raise():
    with pytest.raises(ValueError, match="zero variance"):
        return_moments([0.0, 0.0, 0.0, 0.0])
