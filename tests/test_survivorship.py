import numpy as np
import pytest

from backtest_audit.survivorship import survivorship_hints

T, N = 252 * 5, 40


def _prices(seed=0, t=T, n=N):
    rng = np.random.default_rng(seed)
    return 50 * np.exp(np.cumsum(rng.normal(0.0003, 0.02, size=(t, n)), axis=0))


def codes(rep):
    return {h.code for h in rep.hints}


def test_constant_universe_is_flagged():
    rep = survivorship_hints(_prices())
    assert rep.suspicious
    assert codes(rep) == {"no_exits"}
    assert "None of the 40 assets" in rep.hints[0].message
    assert rep.n_assets == N and rep.years == pytest.approx(5.0)
    assert np.all(rep.universe_size == N)


def test_assets_join_but_never_leave_is_flagged_with_specific_message():
    px = _prices(1)
    px[:300, :8] = np.nan  # 8 later additions, no removals
    rep = survivorship_hints(px)
    assert rep.suspicious
    assert len(rep.entered) == 8 and rep.exited == ()
    assert "join the universe but none" in rep.hints[0].message
    assert rep.universe_size[0] == N - 8 and rep.universe_size[-1] == N


def test_universe_with_exits_is_not_flagged():
    px = _prices(2)
    px[:200, :5] = np.nan  # additions
    px[900:, 5:9] = np.nan  # delistings
    rep = survivorship_hints(px)
    assert not rep.suspicious
    assert rep.exited == (5, 6, 7, 8)
    assert rep.entered == (0, 1, 2, 3, 4)


def test_small_or_short_panels_only_get_info():
    short = survivorship_hints(_prices(3, t=252))
    small = survivorship_hints(_prices(4, n=5))
    for rep in (short, small):
        assert not rep.suspicious
        assert codes(rep) == {"no_exits_short"}


def test_edge_tolerance_ignores_ragged_ends():
    px = _prices(5)
    px[:3, 0] = np.nan
    px[-2:, 1] = np.nan
    rep = survivorship_hints(px)
    assert rep.entered == () and rep.exited == ()
    rep = survivorship_hints(px, edge_tolerance=0)
    assert rep.entered == (0,) and rep.exited == (1,)
    assert not rep.suspicious


def test_gaps_and_empty_columns():
    px = _prices(6, n=10)
    px[100:110, 2] = np.nan
    px[:, 9] = np.nan
    rep = survivorship_hints(px)
    assert rep.with_gaps == (2,)
    assert rep.n_assets == 9
    assert {"gaps", "empty_columns"} <= codes(rep)


def test_pandas_labels_and_summary():
    pd = pytest.importorskip("pandas")
    px = _prices(7)
    px[1_000:, 3] = np.nan
    df = pd.DataFrame(px, columns=[f"A{i:02d}" for i in range(N)])
    rep = survivorship_hints(df)
    assert rep.exited == ("A03",)
    text = rep.summary()
    assert text.startswith("Universe: 40 assets")
    assert "1 exited" in text


@pytest.mark.parametrize(
    "panel,kwargs,match",
    [
        (np.ones(10), {}, "2-D"),
        (np.ones((1, 3)), {}, "at least 2"),
        (np.ones((10, 3)), {"periods_per_year": 0}, "positive"),
    ],
)
def test_validation(panel, kwargs, match):
    with pytest.raises(ValueError, match=match):
        survivorship_hints(panel, **kwargs)
