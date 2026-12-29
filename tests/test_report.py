import json
import math
from dataclasses import replace

import numpy as np
import pytest

from backtest_audit import (
    CombinatorialPurgedCV,
    CPCVAudit,
    CPCVPaths,
    SlippageModel,
    audit_overfitting,
    effective_number_of_trials,
    probabilistic_sharpe_ratio,
    sharpe_hac_standard_error,
)
from backtest_audit.report import ReportThresholds, audit_backtest
from backtest_audit.stats import return_moments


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

    assert grade(1e6) == {
        "deployed_capital": "pass",
        "impact_coefficient": "pass",
        "participation": "pass",
    }
    assert grade(3e7)["participation"] == "warn"
    assert grade(6e7)["deployed_capital"] == "warn"
    assert grade(2e8)["deployed_capital"] == "fail"


def test_capacity_curve_brackets_capital(cross_section):
    w, r, model = cross_section
    rep = audit_backtest(positions=w, returns=r, slippage=model, capital=1e7)
    assert rep.capacity is not None
    assert 1e7 in rep.capacity.capitals
    assert rep.capacity.capitals.min() < 1e7 < rep.capacity.capitals.max()


def test_impact_coefficient_check_uses_the_pessimistic_coefficient(cross_section):
    w, r, model = cross_section
    rep = audit_backtest(positions=w, returns=r, slippage=model, capital=1e6)
    opt = rep.capacity.profit_maximizing_capital
    worse = opt / 1.5**2  # square-root law: capacities scale like Y ** -2

    def checks(capital, **th):
        rep = audit_backtest(
            positions=w,
            returns=r,
            slippage=model,
            capital=capital,
            thresholds=ReportThresholds(**th),
        )
        return {c.name: c for c in rep.section("capacity").checks}

    below, above = checks(0.99 * worse), checks(1.01 * worse)
    assert below["impact_coefficient"].grade == "pass"
    assert above["impact_coefficient"].grade == "warn"
    assert above["deployed_capital"].grade == "pass"
    assert above["impact_coefficient"].value == pytest.approx(1.01, rel=1e-9)
    assert "Y = 1.5" in above["impact_coefficient"].detail
    # a margin of 1 asks the same question as the deployed-capital check
    assert checks(1.01 * worse, impact_margin=1.0)["impact_coefficient"].grade == "pass"
    assert checks(1.01 * opt, impact_margin=1.0)["impact_coefficient"].grade == "warn"


def test_capacity_is_in_the_json(cross_section, momentum):
    w, r, model = cross_section
    rep = audit_backtest(
        positions=w, returns=r, slippage=replace(model, impact_half_life=5.0), capital=1e7
    )
    d = json.loads(json.dumps(rep.to_dict(), allow_nan=False))["capacity"]
    assert d["impact_half_life"] == 5.0
    assert d["capitals"] == pytest.approx(rep.capacity.capitals.tolist())
    assert d["break_even_capital"] == pytest.approx(rep.capacity.break_even_capital)

    # no impact term: break-even is infinite and participation unknown
    pos, ret = momentum
    rep = audit_backtest(
        positions=pos, returns=ret, slippage=SlippageModel(fixed_bps=0.1), capital=1e6
    )
    assert math.isinf(rep.capacity.break_even_capital)
    d = json.loads(json.dumps(rep.to_dict(), allow_nan=False))["capacity"]
    assert d["break_even_capital"] is None
    assert d["max_participation"] == [None] * len(d["capitals"])
    assert d["impact_half_life"] is None

    assert audit_backtest(positions=pos, returns=ret).to_dict()["capacity"] is None


def test_market_data_error_check(cross_section):
    w, r, model = cross_section

    def run(capital, **kw):
        return audit_backtest(
            positions=w,
            returns=r,
            slippage=model,
            capital=capital,
            volatility_error=0.25,
            volume_error=0.5,
            **kw,
        )

    rep = run(1e6)
    unc = rep.capacity_uncertainty
    assert unc is not None and unc.break_even_capital.size == 1_000
    check = {c.name: c for c in rep.section("capacity").checks}["market_data_error"]
    assert check.grade == "pass" and check.value == 0.0
    assert "25% on volatility and 50% on volume" in check.detail

    # at the nominal P&L-maximising capital most draws are below it: mean-one
    # volume errors raise the expected impact
    opt = rep.capacity.profit_maximizing_capital
    above = {c.name: c for c in run(opt).section("capacity").checks}["market_data_error"]
    assert above.grade == "warn"
    assert above.value == pytest.approx(np.mean(opt > unc.profit_maximizing_capital))
    assert above.value > 0.5

    # the threshold is the share of draws allowed above it, and the detail
    # names the capital that passes
    floor = np.quantile(unc.profit_maximizing_capital, 0.1, method="inverted_cdf")
    th = ReportThresholds(capacity_confidence=0.9)
    at_floor = {c.name: c for c in run(floor, thresholds=th).section("capacity").checks}
    assert at_floor["market_data_error"].grade == "pass"
    assert f"at least {floor:,.0f} in 90% of them" in at_floor["market_data_error"].detail
    above_floor = {c.name: c for c in run(1.01 * floor, thresholds=th).section("capacity").checks}
    assert above_floor["market_data_error"].grade == "warn"

    d = json.loads(json.dumps(rep.to_dict(), allow_nan=False))["capacity_uncertainty"]
    assert d["volume_error"] == 0.5 and d["n_draws"] == 1_000
    assert d["sharpe_annualized"]["nominal"] == pytest.approx(rep.capacity.at(1e6))


def test_market_data_error_needs_a_capacity_section(cross_section, momentum):
    w, r, model = cross_section
    rep = audit_backtest(positions=w, returns=r, slippage=model, capital=1e6)
    assert rep.capacity_uncertainty is None
    assert rep.to_dict()["capacity_uncertainty"] is None
    pos, ret = momentum
    with pytest.raises(ValueError, match="need slippage"):
        audit_backtest(positions=pos, returns=ret, volume_error=0.5)
    with pytest.raises(ValueError, match="volume_error"):
        audit_backtest(positions=w, returns=r, slippage=model, capital=1e6, volume_error=-1)
    with pytest.raises(ValueError, match="capacity_confidence"):
        audit_backtest(
            positions=w,
            returns=r,
            slippage=model,
            capital=1e6,
            thresholds=ReportThresholds(capacity_confidence=1.0),
        )
    # no impact term: nothing to draw, no check
    rep = audit_backtest(
        positions=pos,
        returns=ret,
        slippage=SlippageModel(fixed_bps=0.1),
        capital=1e6,
        volume_error=0.5,
    )
    assert rep.capacity_uncertainty is None


def test_impact_margin_below_one_is_rejected(cross_section):
    w, r, model = cross_section
    with pytest.raises(ValueError, match="impact_margin"):
        audit_backtest(
            positions=w,
            returns=r,
            slippage=model,
            capital=1e6,
            thresholds=ReportThresholds(impact_margin=0.8),
        )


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


def _paths(drifts, t=1_000, seed=5):
    """Path returns sharing one noise series plus a per-path component, so each
    path's mean is close to its drift."""
    rng = np.random.default_rng(seed)
    common = rng.normal(0.0, 0.01, size=(t, 1))
    own = rng.normal(0.0, 0.002, size=(t, len(drifts)))
    return common + own + np.asarray(drifts)


def test_cpcv_section_tests_the_path_ensemble():
    m = _paths([0.001, 0.0012, 0.0008, 0.0011, 0.0009])
    rep = audit_backtest(cpcv_paths=m)
    assert [s.key for s in rep.sections] == ["cpcv"]
    a = rep.cpcv
    assert a is not None and a.paths.n_paths == 5
    mo = return_moments(m.mean(axis=1))
    expected = probabilistic_sharpe_ratio(mo.sharpe, mo.n_obs, skew=mo.skew, kurtosis=mo.kurtosis)
    assert a.sharpe == pytest.approx(mo.sharpe)
    assert a.psr == pytest.approx(expected)
    assert rep.section("cpcv").grade == "pass"


def test_cpcv_section_uses_the_report_standard_error():
    m = _paths([0.0005, 0.0006, 0.0004])
    a = audit_backtest(cpcv_paths=m, standard_error="hac").cpcv
    assert a is not None and a.standard_error == "hac"
    assert a.sharpe_se == pytest.approx(sharpe_hac_standard_error(m.mean(axis=1)))
    assert "HAC standard error" in audit_backtest(cpcv_paths=m, standard_error="hac").summary()


def test_hac_bandwidth_reaches_both_sections(edge_trials):
    m = _paths([0.0005, 0.0006, 0.0004])
    kw = dict(standard_error="hac", hac_bandwidth="newey_west")
    rep = audit_backtest(trials=edge_trials[:, :10], cpcv_paths=m, **kw)  # type: ignore[arg-type]
    direct = audit_overfitting(edge_trials[:, :10], **kw)  # type: ignore[arg-type]
    assert rep.overfitting is not None and rep.cpcv is not None
    assert rep.overfitting.sharpe_se_hac == direct.sharpe_se_hac
    assert rep.overfitting.haircut_adjusted_p_value == direct.haircut_adjusted_p_value
    assert rep.cpcv.sharpe_se == sharpe_hac_standard_error(m.mean(axis=1), bandwidth="newey_west")
    d = json.loads(json.dumps(rep.to_dict()))
    assert d["overfitting"]["hac_bandwidth"] == d["cpcv"]["hac_bandwidth"] == "newey_west"
    assert "HAC standard error (Newey-West bandwidth)" in rep.summary()
    assert "Newey-West bandwidth for the HAC errors" in rep.to_markdown()
    plain = audit_backtest(trials=edge_trials[:, :10], cpcv_paths=m, standard_error="hac")
    assert "Newey-West" not in plain.to_markdown()


def test_hac_bandwidth_validation_in_the_report(momentum):
    pos, ret = momentum
    with pytest.raises(ValueError, match="'andrews' or 'newey_west'"):
        audit_backtest(positions=pos, returns=ret, hac_bandwidth="nw")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="'andrews' or 'newey_west'"):
        CPCVAudit.from_paths(
            CPCVPaths.from_returns(_paths([0.0005, 0.0004])),
            hac_bandwidth="nw",  # type: ignore[arg-type]
        )


def test_cpcv_paths_object_and_matrix_agree():
    t = 600
    cv = CombinatorialPurgedCV(n_groups=6, n_test_groups=2)
    rng = np.random.default_rng(2)
    paths = cv.paths(t, [rng.normal(0.0005, 0.01, s.test.size) for s in cv.splits(t)])
    a = audit_backtest(cpcv_paths=paths).cpcv
    b = audit_backtest(cpcv_paths=paths.returns).cpcv
    assert a is not None and b is not None
    assert a.paths is paths
    assert a.psr == b.psr


@pytest.mark.parametrize(
    ("drifts", "psr_grade"),
    [
        ([0.001] * 4, "pass"),
        ([0.0001] * 4, "warn"),
        ([-0.0005] * 4, "fail"),
    ],
)
def test_cpcv_psr_grade(drifts, psr_grade):
    sec = audit_backtest(cpcv_paths=_paths(drifts, t=500)).section("cpcv")
    assert sec.checks[0].name == "cpcv_psr"
    assert sec.checks[0].grade == psr_grade


@pytest.mark.parametrize(
    ("n_losing", "grade"),
    [(0, "pass"), (1, "warn"), (3, "warn"), (4, "fail")],
)
def test_cpcv_losing_paths_grade(n_losing, grade):
    # Ten paths; the default fails above 30% losing.
    drifts = [-0.003] * n_losing + [0.003] * (10 - n_losing)
    check = audit_backtest(cpcv_paths=_paths(drifts)).section("cpcv").checks[1]
    assert check.name == "cpcv_losing_paths"
    assert check.value == pytest.approx(n_losing / 10)
    assert check.grade == grade
    assert check.detail.startswith(f"{n_losing} of 10 paths lose money")


def test_cpcv_thresholds_are_configurable():
    m = _paths([-0.003] + [0.003] * 4)
    default = audit_backtest(cpcv_paths=m)
    assert [c.grade for c in default.section("cpcv").checks] == ["pass", "warn"]
    strict = ReportThresholds(cpcv_loss_fail=0.1, cpcv_psr_pass=default.cpcv.psr + 1e-9)
    sec = audit_backtest(cpcv_paths=m, thresholds=strict).section("cpcv")
    assert [c.grade for c in sec.checks] == ["warn", "fail"]


def test_cpcv_section_follows_overfitting_and_is_in_the_json(edge_trials):
    m = _paths([0.001, 0.0012, 0.0008], t=edge_trials.shape[0])
    rep = audit_backtest(trials=edge_trials, cpcv_paths=m)
    assert [s.key for s in rep.sections] == ["overfitting", "cpcv"]
    d = json.loads(json.dumps(rep.to_dict(), allow_nan=False))
    assert d["cpcv"]["n_paths"] == 3
    assert d["cpcv"]["psr"] == pytest.approx(rep.cpcv.psr)
    assert d["cpcv"]["standard_error"] == "iid"
    assert audit_backtest(trials=edge_trials).to_dict()["cpcv"] is None


def test_cpcv_audit_rejects_flat_or_short_paths():
    with pytest.raises(ValueError, match="zero variance"):
        audit_backtest(cpcv_paths=np.zeros((50, 3)))
    short = CPCVPaths.from_returns(_paths([0.001, 0.002], t=8))
    with pytest.raises(ValueError, match="at least 10 rows"):
        CPCVAudit.from_paths(short, standard_error="hac")
    with pytest.raises(ValueError, match="'iid' or 'hac'"):
        CPCVAudit.from_paths(short, standard_error="newey")  # type: ignore[arg-type]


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


def _cv_paths(offset_sd, seed=0, t=800):
    """Every model trades the same returns; each split adds its own offset, as a
    model fitted on that split's training noise would."""
    cv = CombinatorialPurgedCV(n_groups=8, n_test_groups=2)
    rng = np.random.default_rng(seed)
    r = rng.normal(0.001, 0.01, t)
    return cv.paths(t, [r[s.test] + rng.normal(0.0, offset_sd) for s in cv.splits(t)])


def test_cpcv_correction_widens_the_error():
    paths = _cv_paths(0.001)
    plain = audit_backtest(cpcv_paths=paths).cpcv
    nb = audit_backtest(cpcv_paths=paths, cpcv_correction="nadeau_bengio").cpcv
    assert plain is not None and nb is not None
    factor = paths.nadeau_bengio_factor()
    assert factor > 1
    assert nb.correction == "nadeau_bengio" and nb.correction_factor == factor
    assert nb.sharpe_se == pytest.approx(factor * plain.sharpe_se)
    assert nb.psr < plain.psr
    assert math.isnan(plain.correction_factor) and plain.correction is None


def test_cpcv_correction_never_narrows_the_error():
    paths = _cv_paths(0.0)
    assert paths.nadeau_bengio_factor() < 1
    plain = audit_backtest(cpcv_paths=paths).cpcv
    nb = audit_backtest(cpcv_paths=paths, cpcv_correction="nadeau_bengio").cpcv
    assert plain is not None and nb is not None
    assert nb.sharpe_se == plain.sharpe_se
    assert nb.psr == plain.psr


def test_cpcv_correction_keeps_a_larger_hac_error():
    paths = _cv_paths(0.001)
    hac = audit_backtest(cpcv_paths=paths, standard_error="hac").cpcv
    nb = audit_backtest(
        cpcv_paths=paths, standard_error="hac", cpcv_correction="nadeau_bengio"
    ).cpcv
    iid = audit_backtest(cpcv_paths=paths).cpcv
    assert hac is not None and nb is not None and iid is not None
    expected = max(hac.sharpe_se, paths.nadeau_bengio_factor() * iid.sharpe_se)
    assert nb.sharpe_se == pytest.approx(expected)


def test_cpcv_correction_is_reported():
    rep = audit_backtest(cpcv_paths=_cv_paths(0.001), cpcv_correction="nadeau_bengio")
    assert "Nadeau-Bengio factor" in rep.summary()
    d = rep.to_dict()["cpcv"]
    assert d["correction"] == "nadeau_bengio"
    assert d["correction_factor"] == pytest.approx(rep.cpcv.correction_factor)
    assert "Nadeau-Bengio" in rep.to_markdown()
    assert "Nadeau-Bengio" in rep.to_html()


def test_cpcv_correction_needs_split_assignment():
    with pytest.raises(ValueError, match="from_returns"):
        audit_backtest(cpcv_paths=_paths([0.001, 0.001]), cpcv_correction="nadeau_bengio")
    with pytest.raises(ValueError, match="needs cpcv_paths"):
        audit_backtest(trials=np.zeros((10, 2)) + 1, cpcv_correction="nadeau_bengio")
    with pytest.raises(ValueError, match="correction must be"):
        audit_backtest(cpcv_paths=_cv_paths(0.0), cpcv_correction="bootstrap")  # type: ignore[arg-type]
