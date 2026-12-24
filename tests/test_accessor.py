import numpy as np
import pytest

pd = pytest.importorskip("pandas")

import backtest_audit.accessor  # noqa: E402, F401  (registers .audit)
from backtest_audit import (  # noqa: E402
    audit_overfitting,
    haircut_sharpe_ratios,
    min_track_record_length,
    probabilistic_sharpe_ratio,
    probability_of_backtest_overfitting,
    return_moments,
    sharpe_hac_standard_error,
    sharpe_ratio,
)
from backtest_audit.accessor import infer_periods_per_year  # noqa: E402


@pytest.mark.parametrize(
    ("index", "expected"),
    [
        (pd.bdate_range("2020-01-01", periods=1_000), 252.0),
        (pd.date_range("2020-01-01", periods=1_000, freq="D"), 365.0),
        (pd.date_range("2020-01-03", periods=200, freq="W-FRI"), 52.0),
        (pd.date_range("2010-01-31", periods=120, freq="ME"), 12.0),
        (pd.date_range("2000-03-31", periods=40, freq="QE"), 4.0),
        (pd.date_range("1990-12-31", periods=30, freq="YE"), 1.0),
    ],
)
def test_conventional_frequencies(index, expected):
    assert infer_periods_per_year(index) == expected


def test_trading_calendar_with_holidays_and_gaps():
    # about 9 holidays a year removed from business days, plus a missing week
    days = pd.bdate_range("2015-01-01", "2024-12-31")
    rng = np.random.default_rng(3)
    keep = rng.random(days.size) > 9 / 261
    keep[500:505] = False
    assert infer_periods_per_year(days[keep]) == 252.0


def test_intraday_bars_are_not_snapped():
    # 30-minute bars over 6.5 trading hours (13 a day) on business days
    days = pd.bdate_range("2023-01-02", periods=252)
    bars = pd.DatetimeIndex(
        [
            d + pd.Timedelta(hours=9, minutes=30) + i * pd.Timedelta(minutes=30)
            for d in days
            for i in range(13)
        ]
    )
    assert infer_periods_per_year(bars) == pytest.approx(13 * 261, rel=0.02)


@pytest.mark.parametrize(
    "index",
    [
        pd.RangeIndex(100),
        pd.date_range("2020-01-01", periods=2),
        pd.date_range("2020-01-01", periods=10)[::-1],
        pd.DatetimeIndex(["2020-01-01", "2020-01-02", "2020-01-02", "2020-01-03"]),
        None,
    ],
)
def test_returns_none_when_it_cannot_tell(index):
    assert infer_periods_per_year(index) is None


@pytest.fixture
def trials():
    rng = np.random.default_rng(7)
    m = rng.normal(0.0, 0.01, size=(756, 8))
    m[:, 5] += 0.002
    index = pd.bdate_range("2021-01-04", periods=756)
    return pd.DataFrame(m, index=index, columns=[f"lookback_{k}" for k in range(5, 45, 5)])


def test_series_matches_functional_api(trials):
    s = trials["lookback_30"]
    r = s.to_numpy()
    mom = return_moments(r)
    assert s.audit.sharpe() == sharpe_ratio(r)
    assert s.audit.sharpe(annualize=True) == pytest.approx(sharpe_ratio(r) * np.sqrt(252))
    assert s.audit.psr() == probabilistic_sharpe_ratio(
        mom.sharpe, mom.n_obs, skew=mom.skew, kurtosis=mom.kurtosis
    )
    assert s.audit.psr(standard_error="hac") == probabilistic_sharpe_ratio(
        mom.sharpe, mom.n_obs, standard_error=sharpe_hac_standard_error(r)
    )
    assert s.audit.min_track_record_length(benchmark=0.01) == min_track_record_length(
        mom.sharpe, benchmark=0.01, skew=mom.skew, kurtosis=mom.kurtosis
    )
    iv = s.audit.sharpe_interval(n_boot=200, seed=1)
    assert iv.lower < iv.sharpe < iv.upper


def test_periods_per_year_follows_the_index(trials):
    weekly = trials.iloc[::5].set_axis(pd.date_range("2021-01-08", periods=152, freq="W-FRI"))
    s = weekly["lookback_5"]
    assert s.audit.periods_per_year() == 52.0
    assert s.audit.sharpe(annualize=True) == pytest.approx(s.audit.sharpe() * np.sqrt(52))
    assert s.audit.sharpe(annualize=True, periods_per_year=12) == pytest.approx(
        s.audit.sharpe() * np.sqrt(12)
    )
    assert trials.reset_index(drop=True).audit.periods_per_year() == 252.0


def test_frame_results_are_labelled(trials):
    sr = trials.audit.sharpe()
    assert list(sr.index) == list(trials.columns)
    assert sr.idxmax() == "lookback_30"
    np.testing.assert_allclose(sr.to_numpy(), trials.mean() / trials.std())
    psr = trials.audit.psr()
    assert psr["lookback_30"] == trials["lookback_30"].audit.psr()
    mintrl = trials.audit.min_track_record_length()
    assert mintrl.name == "min_track_record_length"
    assert mintrl["lookback_30"] < 756


def test_frame_haircut_matches_functional_api(trials):
    table = trials.audit.haircut(method="holm")
    expected = haircut_sharpe_ratios(trials.audit.sharpe().to_numpy(), 756, method="holm")
    assert list(table.columns) == [
        "sharpe",
        "haircut_sharpe",
        "haircut",
        "p_value",
        "adjusted_p_value",
    ]
    np.testing.assert_allclose(table["adjusted_p_value"], expected.adjusted_p_value)
    assert list(table.index) == list(trials.columns)


def test_frame_maxt_haircut_gets_the_correlation(trials):
    table = trials.audit.haircut(method="maxt", seed=3)
    m = trials.to_numpy()
    expected = haircut_sharpe_ratios(
        trials.audit.sharpe().to_numpy(),
        756,
        method="maxt",
        correlation=np.corrcoef(m, rowvar=False),
        seed=3,
    )
    np.testing.assert_allclose(table["haircut_sharpe"], expected.haircut_sharpe)


def test_frame_pbo_and_overfitting(trials):
    res = trials.audit.pbo(n_splits=8)
    assert res.pbo == probability_of_backtest_overfitting(trials.to_numpy(), n_splits=8).pbo
    audit = trials.audit.overfitting(selected="lookback_10", n_splits=8)
    expected = audit_overfitting(trials.to_numpy(), selected=1, n_splits=8)
    assert audit.selected == 1
    assert audit.dsr.dsr == expected.dsr.dsr
    assert audit.periods_per_year == 252.0


def test_overfitting_annualises_with_the_inferred_frequency(trials):
    monthly = trials.iloc[:60].set_axis(pd.date_range("2016-01-31", periods=60, freq="ME"))
    audit = monthly.audit.overfitting(n_splits=4)
    assert audit.periods_per_year == 12.0
    assert audit.sharpe_annualized == pytest.approx(audit.sharpe * np.sqrt(12))


def test_nan_is_rejected_not_dropped(trials):
    trials.iloc[0, 2] = np.nan
    with pytest.raises(ValueError, match="lookback_15"):
        trials.audit.sharpe()
    with pytest.raises(ValueError, match="lookback_15"):
        trials.audit.overfitting()
    with pytest.raises(ValueError, match="NaN"):
        trials["lookback_15"].audit.psr()


def test_nullable_missing_values_are_rejected():
    s = pd.Series([0.01, None, -0.02, 0.03], dtype="Float64")
    with pytest.raises(ValueError, match="NaN"):
        s.audit.sharpe()


def test_selected_label_must_exist_and_be_unique(trials):
    with pytest.raises(KeyError):
        trials.audit.overfitting(selected="lookback_99")
    dup = trials.set_axis(["a", "a", *trials.columns[2:]], axis=1)
    with pytest.raises(ValueError, match="not unique"):
        dup.audit.overfitting(selected="a")


def test_haircut_rejects_flat_configuration(trials):
    trials["flat"] = 0.0
    with pytest.raises(ValueError, match="zero variance"):
        trials.audit.haircut()
