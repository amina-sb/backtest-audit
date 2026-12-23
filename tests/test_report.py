import json
import math

import numpy as np
import pytest

from backtest_audit import SlippageModel, audit_overfitting, effective_number_of_trials
from backtest_audit.report import ReportThresholds, audit_backtest


@pytest.fixture(scope="module")
def edge_trials():
    rng = np.random.default_rng(1)
    m = rng.normal(0.0, 0.01, size=(2_000, 50))
    m[:, 3] += 0.0015
    return m


@pytest.fixture(scope="module")
def momentum():
    """Single asset with mild autocorrelation, traded on the sign of the last bar."""
    rng = np.random.default_rng(3)
    eps = rng.normal(0.0, 0.01, size=3_000)
    r = np.empty_like(eps)
    r[0] = eps[0]
    for t in range(1, r.size):
        r[t] = 0.1 * r[t - 1] + eps[t]
    return np.sign(r), r


@pytest.fixture(scope="module")
def cross_section():
    """Slow forecast over 20 assets with a weak edge (as in the README capacity example)."""
    rng = np.random.default_rng(7)
    t, n = 1_500, 20
    vol = rng.uniform(0.01, 0.03, size=n)
    adv = rng.lognormal(np.log(2e8), 0.8, size=n)
    f = np.empty((t, n))
    f[0] = rng.normal(size=n)
    for i in range(1, t):
        f[i] = 0.98 * f[i - 1] + 0.2 * rng.normal(size=n)
    f /= f.std()
    r = rng.normal(size=(t, n)) * vol
    r[1:] += 0.02 * vol * f[:-1]
    w = f / vol
    w /= np.abs(w).sum(axis=1, keepdims=True)
    model = SlippageModel(fixed_bps=0.5, spread=0.0005, volatility=vol, dollar_volume=adv)
    return w, r, model


def test_sections_follow_inputs(edge_trials, momentum):
    pos, ret = momentum
    rep = audit_backtest(trials=edge_trials)
    assert [s.key for s in rep.sections] == ["overfitting"]
    assert rep.costs is None and rep.cost_bps is None

    rep = audit_backtest(positions=pos, returns=ret)
    assert [s.key for s in rep.sections] == ["timing", "costs"]
    assert rep.overfitting is None


def test_overfitting_section_matches_audit(edge_trials):
    rep = audit_backtest(trials=edge_trials)
    assert rep.overfitting is not None
    assert rep.section("overfitting").checks == tuple(rep.overfitting.checks())
    assert rep.grade == rep.overfitting.grade == "pass"


def test_interval_reaches_the_overfitting_audit(edge_trials):
    rep = audit_backtest(trials=edge_trials, interval="studentized", seed=3)
    assert rep.overfitting is not None
    direct = audit_overfitting(edge_trials, interval="studentized", seed=3)
    assert rep.overfitting.sharpe_interval == direct.sharpe_interval
    assert json.loads(json.dumps(rep.to_dict()))["overfitting"]["sharpe_interval"] is not None
    ci = direct.sharpe_interval
    assert ci is not None
    line = rep.summary().splitlines()[2]
    assert line.startswith("    annualised Sharpe 2.47, 95% studentized bootstrap interval")
    assert line.endswith(f"{ci.upper * math.sqrt(252):.2f}")
    assert "bootstrap interval" not in audit_backtest(trials=edge_trials).summary()


def test_trial_max_lag_reaches_the_overfitting_audit():
    rng = np.random.default_rng(5)
    e = rng.normal(0.0, 0.01, size=(1_010, 6))
    trials = np.hstack([e[10 - lag : e.shape[0] - lag] for lag in (0, 10)])
    eff = effective_number_of_trials(trials, correlation="long_run", max_lag=10)
    kw = dict(haircut_method="maxt", trial_correlation="long_run", trial_max_lag=10)
    rep = audit_backtest(trials=trials, n_trials=eff, **kw)  # type: ignore[arg-type]
    direct = audit_overfitting(trials, n_trials=eff, **kw)  # type: ignore[arg-type]
    assert rep.overfitting is not None
    assert rep.overfitting.haircut_adjusted_p_value == direct.haircut_adjusted_p_value
    assert rep.to_dict()["overfitting"]["trial_max_lag"] == 10
    md = rep.to_markdown()
    assert "mean long-run correlation" in md and "aligned up to 10 bars" in md
    assert "long-run correlation of the trials, lagged trials aligned up to 10 bars" in md


def test_cost_grade_against_assumed_cost(momentum):
    pos, ret = momentum
    # break-even is about 10.6 bps (README example)
    grades = {
        c: audit_backtest(positions=pos, returns=ret, cost_bps=c).section("costs").grade
        for c in (2.0, 7.0, 15.0)
    }
    assert grades == {2.0: "pass", 7.0: "warn", 15.0: "fail"}


def test_cost_grid_includes_assumed_cost(momentum):
    pos, ret = momentum
    rep = audit_backtest(positions=pos, returns=ret, cost_bps=3.7)
    assert rep.costs is not None
    assert 3.7 in rep.costs.costs_bps
    net = {c.name: c for c in rep.section("costs").checks}["net_sharpe"]
    assert net.value == pytest.approx(rep.costs.at(3.7))


def test_cost_margin_threshold(momentum):
    pos, ret = momentum
    th = ReportThresholds(cost_margin=1.2)
    rep = audit_backtest(positions=pos, returns=ret, cost_bps=7.0, thresholds=th)
    assert rep.section("costs").grade == "pass"


def test_capacity_grades(cross_section):
    w, r, model = cross_section

    # break-even about 95m, P&L-maximising about 42m, 10% participation near 23m
    def grade(capital):
        rep = audit_backtest(positions=w, returns=r, slippage=model, capital=capital)
        return {c.name: c.grade for c in rep.section("capacity").checks}

    assert grade(1e6) == {"deployed_capital": "pass", "participation": "pass"}
    assert grade(3e7)["participation"] == "warn"
    assert grade(6e7)["deployed_capital"] == "warn"
    assert grade(2e8)["deployed_capital"] == "fail"


def test_capacity_curve_brackets_capital(cross_section):
    w, r, model = cross_section
    rep = audit_backtest(positions=w, returns=r, slippage=model, capital=1e7)
    assert rep.capacity is not None
    assert 1e7 in rep.capacity.capitals
    assert rep.capacity.capitals.min() < 1e7 < rep.capacity.capitals.max()


def test_capacity_without_volume_has_no_participation_check(momentum):
    pos, ret = momentum
    model = SlippageModel(fixed_bps=1.0)
    rep = audit_backtest(positions=pos, returns=ret, slippage=model, capital=1e6)
    names = [c.name for c in rep.section("capacity").checks]
    assert names == ["deployed_capital"]


def test_leaky_signal_warns_but_never_fails():
    rng = np.random.default_rng(1)
    ret = rng.normal(0.0, 0.01, size=2_000)
    leaky = np.append(np.sign(ret[1:]), 0.0)
    rep = audit_backtest(positions=leaky, returns=ret, cost_bps=0.0)
    timing = rep.section("timing")
    assert timing.grade == "warn"
    assert len(timing.checks) == 2


def test_survivorship_section():
    rng = np.random.default_rng(0)
    prices = 50 * np.exp(np.cumsum(rng.normal(0.0003, 0.02, size=(1_260, 40)), axis=0))
    with_exits = prices.copy()
    with_exits[900:, :5] = np.nan  # five delistings
    assert audit_backtest(universe=with_exits).section("survivorship").grade == "pass"
    prices[:300, :8] = np.nan  # additions only
    biased = audit_backtest(universe=prices)
    assert biased.section("survivorship").grade == "warn"
    assert biased.grade == "warn"


def test_overall_grade_is_worst(edge_trials, momentum):
    pos, ret = momentum
    rep = audit_backtest(trials=edge_trials, positions=pos, returns=ret, cost_bps=15.0)
    assert rep.section("overfitting").grade == "pass"
    assert rep.section("costs").grade == "fail"
    assert rep.grade == "fail"


def test_to_dict_is_strict_json(momentum):
    rng = np.random.default_rng(5)
    losing = rng.normal(-0.005, 0.01, size=(500, 10))  # every SR < 0: MinTRL is infinite
    pos, ret = momentum
    rep = audit_backtest(trials=losing, positions=pos, returns=ret)
    d = json.loads(json.dumps(rep.to_dict(), allow_nan=False))
    assert d["grade"] == rep.grade
    checks = {c["name"]: c for s in d["sections"] for c in s["checks"]}
    assert checks["min_track_record_length"]["value"] is None
    assert math.isinf(rep.overfitting.min_track_record_length)
    assert d["overfitting"]["min_track_record_length"] is None
    assert d["overfitting"]["selected"] == rep.overfitting.selected
    assert d["overfitting"]["pbo"] == pytest.approx(rep.overfitting.pbo.pbo)

    d = json.loads(json.dumps(audit_backtest(positions=pos, returns=ret).to_dict()))
    assert d["overfitting"] is None


def test_summary_lists_every_check(edge_trials, momentum):
    pos, ret = momentum
    rep = audit_backtest(trials=edge_trials, positions=pos, returns=ret)
    text = rep.summary()
    assert text.startswith(f"Backtest audit: {rep.grade.upper()}")
    for s in rep.sections:
        for c in s.checks:
            assert c.name in text


def test_unknown_section_raises(edge_trials):
    with pytest.raises(KeyError, match="costs"):
        audit_backtest(trials=edge_trials).section("costs")


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({}, "nothing to audit"),
        ({"positions": np.ones(50)}, "together"),
        ({"trials": np.ones((50, 2)), "capital": 1e6}, "together"),
        ({"trials": np.ones((50, 2)), "slippage": SlippageModel(), "capital": 1e6}, "positions"),
        ({"positions": np.ones(50), "returns": np.zeros(50), "cost_bps": -1.0}, "cost_bps"),
    ],
)
def test_invalid_arguments(kwargs, match):
    with pytest.raises(ValueError, match=match):
        audit_backtest(**kwargs)
