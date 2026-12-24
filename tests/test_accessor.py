import numpy as np
import pytest

pd = pytest.importorskip("pandas")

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
