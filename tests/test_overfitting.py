import json
import math

import numpy as np
import pytest

from backtest_audit import (
    audit_overfitting,
    bootstrap_haircut_sharpe_ratios,
    haircut_sharpe_ratios,
    long_run_correlation,
    sharpe_confidence_interval,
    sharpe_hac_standard_error,
)
from backtest_audit.overfitting import Thresholds
from backtest_audit.sharpe import (
    deflated_sharpe_ratio_from_trials,
    min_track_record_length,
    probabilistic_sharpe_ratio,
)
from backtest_audit.stats import return_moments
from backtest_audit.trials import effective_number_of_trials


@pytest.fixture(scope="module")
def noise_trials():
    rng = np.random.default_rng(7)
    return rng.normal(0.0, 0.01, size=(1_000, 100))


@pytest.fixture(scope="module")
def edge_trials():
    rng = np.random.default_rng(1)
    m = rng.normal(0.0, 0.01, size=(2_000, 50))
    m[:, 3] += 0.0015
    return m


@pytest.fixture(scope="module")
def shared_edge_trials():
    """24 configurations with a common annual Sharpe ratio of 1.5, correlation 0.9."""
    rng = np.random.default_rng(2)
    common = rng.standard_normal((1_008, 1))
    own = rng.standard_normal((1_008, 24))
    return 0.01 * (np.sqrt(0.9) * common + np.sqrt(0.1) * own + 1.5 / np.sqrt(252))


def test_noise_search_fails(noise_trials):
    audit = audit_overfitting(noise_trials)
    assert audit.grade == "fail"
    grades = {c.name: c.grade for c in audit.checks()}
    assert grades["multiple_testing_haircut"] == "fail"
    assert grades["deflated_sharpe_ratio"] in {"warn", "fail"}
    assert audit.psr > 0.95  # the trap the audit exists to catch


def test_genuine_edge_passes(edge_trials):
    audit = audit_overfitting(edge_trials)
    assert audit.selected == 3
    assert audit.grade == "pass", audit.summary()
    assert audit.pbo is not None and audit.pbo.pbo < 0.01
    assert audit.n_obs >= audit.min_track_record_length
    assert 0 <= audit.haircut < 1


def test_pbo_check_reports_the_oos_loss_probability(edge_trials, noise_trials):
    for trials in (edge_trials, noise_trials):
        audit = audit_overfitting(trials)
        assert audit.pbo is not None
        (check,) = [c for c in audit.checks() if c.name == "probability_of_backtest_overfitting"]
        assert check.detail.endswith(f"lost money OOS in {audit.pbo.prob_oos_loss:.1%}")


def _pbo_check(audit):
    (check,) = [c for c in audit.checks() if c.name == "probability_of_backtest_overfitting"]
    return check


def test_shared_edge_downgrades_a_failing_pbo_to_warn(shared_edge_trials):
    audit = audit_overfitting(shared_edge_trials)
    assert audit.pbo is not None
    assert audit.pbo.pbo >= 0.5
    assert 0.0 < audit.pbo.prob_oos_loss <= 0.05
    check = _pbo_check(audit)
    assert check.grade == "warn"
    assert check.value == audit.pbo.pbo
    assert "share an edge" in check.detail

    loss = audit.pbo.prob_oos_loss
    for limit, grade in ((loss, "warn"), (loss / 2, "fail"), (None, "fail")):
        th = Thresholds(pbo_shared_edge_loss=limit)
        check = _pbo_check(audit_overfitting(shared_edge_trials, thresholds=th))
        assert check.grade == grade, limit
        assert ("share an edge" in check.detail) == (grade == "warn")


def test_shared_edge_never_upgrades_a_warning(shared_edge_trials):
    audit = audit_overfitting(shared_edge_trials, thresholds=Thresholds(pbo_fail=0.9))
    check = _pbo_check(audit)
    assert check.grade == "warn"
    assert "share an edge" not in check.detail


def test_noise_is_not_mistaken_for_a_shared_edge(noise_trials):
    audit = audit_overfitting(noise_trials)
    assert audit.pbo is not None and audit.pbo.prob_oos_loss > 0.05
    no_rule = audit_overfitting(noise_trials, thresholds=Thresholds(pbo_shared_edge_loss=None))
    assert _pbo_check(audit) == _pbo_check(no_rule)


def test_audit_numbers_match_building_blocks(noise_trials):
    audit = audit_overfitting(noise_trials, periods_per_year=252)
    ref = deflated_sharpe_ratio_from_trials(noise_trials)
    assert audit.dsr.dsr == pytest.approx(ref.dsr)
    assert audit.sharpe == pytest.approx(ref.sharpe)
    assert audit.sharpe_annualized == pytest.approx(ref.sharpe * math.sqrt(252))
    assert audit.pbo is not None and audit.pbo.n_splits == 16


def test_selected_and_n_trials(edge_trials):
    audit = audit_overfitting(edge_trials, selected=10, n_trials=500)
    assert audit.selected == 10
    assert audit.n_trials == 500
    assert audit.dsr.n_trials == 500


def test_short_history_reduces_splits_or_skips_pbo():
    rng = np.random.default_rng(2)
    audit = audit_overfitting(rng.normal(0.001, 0.01, size=(13, 4)))
    assert audit.pbo is not None and audit.pbo.n_splits == 6
    audit = audit_overfitting(rng.normal(0.001, 0.01, size=(3, 4)))
    assert audit.pbo is None
    assert "probability_of_backtest_overfitting" not in {c.name for c in audit.checks()}


def test_thresholds_change_grades(edge_trials):
    strict = Thresholds(dsr_pass=1.01, dsr_fail=0.0)
    audit = audit_overfitting(edge_trials, thresholds=strict)
    dsr_check = next(c for c in audit.checks() if c.name == "deflated_sharpe_ratio")
    assert dsr_check.grade == "warn"
    assert audit.grade == "warn"


def test_negative_sharpe_track_record_fails():
    rng = np.random.default_rng(3)
    m = rng.normal(-0.001, 0.01, size=(500, 5))
    audit = audit_overfitting(m)
    mtrl = next(c for c in audit.checks() if c.name == "min_track_record_length")
    assert math.isinf(audit.min_track_record_length)
    assert mtrl.grade == "fail"


def test_summary_and_json_serialisation(edge_trials):
    audit = audit_overfitting(edge_trials)
    text = audit.summary()
    assert text.startswith("Overfitting audit: PASS")
    for name in ("deflated_sharpe_ratio", "probability_of_backtest_overfitting"):
        assert name in text
    payload = json.loads(json.dumps(audit.to_dict()))
    assert payload["grade"] == "pass"
    assert payload["selected"] == 3
    assert len(payload["checks"]) == 5
    assert payload["se_ratio"] == pytest.approx(audit.se_ratio)
    assert payload["dsr_hac"] == pytest.approx(audit.dsr_hac)
    assert payload["pbo_prob_oos_loss"] == pytest.approx(audit.pbo.prob_oos_loss)
    assert payload["thresholds"]["pbo_shared_edge_loss"] == 0.05


def _overlapping_trials(rng, t, n, window, edge):
    """Trials whose returns are rolling sums of i.i.d. noise (overlapping holding periods)."""
    noise = rng.normal(0.0, 0.01, size=(t + window - 1, n))
    m = np.lib.stride_tricks.sliding_window_view(noise, window, axis=0).sum(axis=-1)
    m[:, 0] += edge
    return m


def test_serial_dependence_passes_for_independent_returns(edge_trials):
    audit = audit_overfitting(edge_trials)
    check = next(c for c in audit.checks() if c.name == "serial_dependence")
    assert check.grade == "pass"
    assert 0.9 < audit.se_ratio < 1.1
    assert check.value == audit.se_ratio


def test_serial_dependence_warns_for_overlapping_returns():
    rng = np.random.default_rng(5)
    m = _overlapping_trials(rng, 1_500, 20, window=5, edge=0.004)
    audit = audit_overfitting(m)
    assert audit.selected == 0
    check = next(c for c in audit.checks() if c.name == "serial_dependence")
    assert check.grade == "warn"
    # Five overlapping periods: the long-run variance is about 5x the variance.
    assert 1.8 < audit.se_ratio < 2.6
    assert audit.dsr_hac < audit.dsr.dsr
    assert audit.min_track_record_length_hac > 3 * audit.min_track_record_length
    assert f"DSR = {audit.dsr_hac:.3f}" in check.detail
    assert f"MinTRL = {math.ceil(audit.min_track_record_length_hac)}" in check.detail
    # The i.i.d. error lets the DSR pass; the HAC error would not.
    dsr_check = next(c for c in audit.checks() if c.name == "deflated_sharpe_ratio")
    assert dsr_check.grade == "pass"
    assert audit.dsr_hac < audit.thresholds.dsr_pass


def test_serial_dependence_numbers_match_building_blocks():
    rng = np.random.default_rng(6)
    m = _overlapping_trials(rng, 800, 10, window=3, edge=0.002)
    audit = audit_overfitting(m, selected=0)
    x = m[:, 0]
    mom = return_moments(x)
    assert audit.sharpe_se_hac == pytest.approx(sharpe_hac_standard_error(x), rel=1e-12)
    assert audit.psr == pytest.approx(
        probabilistic_sharpe_ratio(mom.sharpe, mom.n_obs, standard_error=audit.sharpe_se_iid)
    )
    assert audit.dsr_hac == pytest.approx(
        probabilistic_sharpe_ratio(
            mom.sharpe,
            mom.n_obs,
            benchmark=audit.dsr.expected_max_sharpe,
            standard_error=audit.sharpe_se_hac,
        )
    )
    assert audit.min_track_record_length == pytest.approx(
        min_track_record_length(mom.sharpe, skew=mom.skew, kurtosis=mom.kurtosis)
    )
    # MinTRL - 1 scales with the variance of the Sharpe ratio.
    assert audit.min_track_record_length_hac - 1 == pytest.approx(
        audit.se_ratio**2 * (audit.min_track_record_length - 1)
    )


def test_serial_dependence_threshold_and_short_series(edge_trials):
    audit = audit_overfitting(edge_trials, thresholds=Thresholds(se_ratio_warn=0.5))
    check = next(c for c in audit.checks() if c.name == "serial_dependence")
    assert check.grade == "warn"
    rng = np.random.default_rng(4)
    short = audit_overfitting(rng.normal(0.001, 0.01, size=(9, 4)))
    assert math.isnan(short.sharpe_se_hac) and math.isnan(short.se_ratio)
    assert "serial_dependence" not in {c.name for c in short.checks()}
    assert len(short.checks()) == 4


def test_hac_grading_uses_the_hac_error_everywhere():
    rng = np.random.default_rng(5)
    m = _overlapping_trials(rng, 1_500, 20, window=5, edge=0.004)
    iid = audit_overfitting(m)
    hac = audit_overfitting(m, standard_error="hac")
    assert hac.standard_error == "hac"
    assert hac.sharpe_se_hac == iid.sharpe_se_hac
    assert hac.dsr.dsr == pytest.approx(iid.dsr_hac)
    assert hac.dsr.dsr == hac.dsr_hac
    assert hac.min_track_record_length == pytest.approx(iid.min_track_record_length_hac)
    assert hac.psr == pytest.approx(
        probabilistic_sharpe_ratio(hac.sharpe, hac.n_obs, standard_error=hac.sharpe_se_hac)
    )
    # Each trial's p-value uses its own HAC error, which is about sqrt(5) times larger.
    assert hac.haircut_adjusted_p_value > iid.haircut_adjusted_p_value
    assert hac.haircut_sharpe < iid.haircut_sharpe
    grades = {c.name: c.grade for c in hac.checks()}
    assert grades["deflated_sharpe_ratio"] == "warn"  # 0.79 with the HAC error
    assert grades["serial_dependence"] == "pass"
    assert hac.to_dict()["standard_error"] == "hac"


def test_hac_grading_changes_little_for_independent_returns(edge_trials):
    iid = audit_overfitting(edge_trials)
    hac = audit_overfitting(edge_trials, standard_error="hac")
    assert [c.grade for c in hac.checks()] == [c.grade for c in iid.checks()]
    assert hac.min_track_record_length == pytest.approx(iid.min_track_record_length, rel=0.2)
    assert hac.pbo is not None and iid.pbo is not None and hac.pbo.pbo == iid.pbo.pbo


def test_hac_grading_validation():
    rng = np.random.default_rng(4)
    with pytest.raises(ValueError, match="at least 10 observations"):
        audit_overfitting(rng.normal(0.001, 0.01, size=(9, 4)), standard_error="hac")
    with pytest.raises(ValueError, match="'iid' or 'hac'"):
        audit_overfitting(rng.normal(0.001, 0.01, size=(50, 4)), standard_error="nw")


def _garch_trials(rng, t, n, edge):
    """GARCH(1, 1) trials with unit variance; column 0 has a per-period mean of ``edge``."""
    e = rng.standard_normal((t, n))
    x = np.empty((t, n))
    h = np.ones(n)
    for i in range(t):
        if i:
            h = 0.05 + 0.1 * x[i - 1] ** 2 + 0.85 * h
        x[i] = np.sqrt(h) * e[i]
    x[:, 0] += edge
    return x


def test_newey_west_bandwidth_in_the_audit():
    rng = np.random.default_rng(23)
    m = _garch_trials(rng, 3_000, 6, edge=0.5)
    andrews = audit_overfitting(m, standard_error="hac")
    nw = audit_overfitting(m, standard_error="hac", hac_bandwidth="newey_west")
    assert andrews.hac_bandwidth == "andrews" and nw.hac_bandwidth == "newey_west"
    assert andrews.sharpe_se_hac == sharpe_hac_standard_error(m[:, 0])
    assert nw.sharpe_se_hac == sharpe_hac_standard_error(m[:, 0], bandwidth="newey_west")
    # Persistent volatility at a large Sharpe ratio: the Newey-West error is larger.
    assert nw.sharpe_se_hac > andrews.sharpe_se_hac
    assert nw.min_track_record_length > andrews.min_track_record_length
    assert nw.psr == pytest.approx(
        probabilistic_sharpe_ratio(nw.sharpe, nw.n_obs, standard_error=nw.sharpe_se_hac)
    )
    (check,) = [c for c in nw.checks() if c.name == "serial_dependence"]
    assert check.detail.startswith("HAC standard error (Newey-West bandwidth) is")
    assert json.loads(json.dumps(nw.to_dict()))["hac_bandwidth"] == "newey_west"


def test_newey_west_bandwidth_with_iid_grading():
    rng = np.random.default_rng(23)
    m = _garch_trials(rng, 3_000, 6, edge=0.5)
    iid = audit_overfitting(m)
    nw = audit_overfitting(m, hac_bandwidth="newey_west")
    # The graded numbers keep the i.i.d. error; only the comparison moves.
    assert nw.psr == iid.psr and nw.dsr == iid.dsr
    assert nw.haircut_adjusted_p_value == iid.haircut_adjusted_p_value
    assert nw.se_ratio > iid.se_ratio
    assert nw.dsr_hac <= iid.dsr_hac


def test_bootstrap_haircut_ignores_the_hac_bandwidth(edge_trials):
    m = edge_trials[:500, :8]
    kw = dict(haircut_method="bootstrap_maxt", seed=3)
    andrews = audit_overfitting(m, **kw)
    nw = audit_overfitting(m, hac_bandwidth="newey_west", **kw)
    assert nw.haircut_adjusted_p_value == andrews.haircut_adjusted_p_value


def test_hac_bandwidth_validation():
    rng = np.random.default_rng(4)
    with pytest.raises(ValueError, match="'andrews' or 'newey_west'"):
        audit_overfitting(rng.normal(0.001, 0.01, size=(50, 4)), hac_bandwidth="bartlett")


def test_effective_trials_in_the_audit(shared_edge_trials):
    eff = effective_number_of_trials(shared_edge_trials)
    plain = audit_overfitting(shared_edge_trials)
    res = audit_overfitting(shared_edge_trials, n_trials=eff)
    assert res.effective_trials is eff
    assert res.n_trials == 24
    assert res.dsr == deflated_sharpe_ratio_from_trials(shared_edge_trials, n_trials=eff)
    # PBO and the haircut do not change.
    assert res.haircut_adjusted_p_value == plain.haircut_adjusted_p_value
    assert res.pbo is not None and plain.pbo is not None and res.pbo.pbo == plain.pbo.pbo
    (check,) = [c for c in res.checks() if c.name == "deflated_sharpe_ratio"]
    assert f"24 correlated unskilled trials, {eff.n_effective:.1f} effective" in check.detail
    assert "effective trials" in res.summary()
    d = json.loads(json.dumps(res.to_dict()))
    assert d["effective_trials"]["n_effective"] == pytest.approx(eff.n_effective)
    assert plain.to_dict()["effective_trials"] is None


def test_effective_trials_scale_the_benchmark_with_the_hac_error():
    rng = np.random.default_rng(6)
    m = _overlapping_trials(rng, 1_500, 20, window=5, edge=0.004)
    eff = effective_number_of_trials(m)
    iid = audit_overfitting(m, n_trials=eff)
    hac = audit_overfitting(m, n_trials=eff, standard_error="hac")
    ratio = iid.se_ratio
    assert ratio > 1.5
    assert hac.dsr.expected_max_sharpe == pytest.approx(iid.dsr.expected_max_sharpe * ratio)
    assert hac.dsr.dsr == pytest.approx(iid.dsr_hac)


def test_effective_trials_must_match_the_audited_matrix(edge_trials):
    eff = effective_number_of_trials(edge_trials[:, :10])
    with pytest.raises(ValueError, match="estimated from 10 trials"):
        audit_overfitting(edge_trials, n_trials=eff)


def test_maxt_haircut_in_the_audit(shared_edge_trials):
    bonf = audit_overfitting(shared_edge_trials, haircut_method="bonferroni")
    res = audit_overfitting(shared_edge_trials, haircut_method="maxt")
    sharpes = shared_edge_trials.mean(0) / shared_edge_trials.std(0, ddof=1)
    expected = haircut_sharpe_ratios(
        sharpes,
        shared_edge_trials.shape[0],
        method="maxt",
        correlation=np.corrcoef(shared_edge_trials, rowvar=False),
    )
    assert res.haircut_adjusted_p_value == expected.adjusted_p_value[res.selected]
    assert res.haircut_adjusted_p_value < bonf.haircut_adjusted_p_value
    assert res.haircut_sharpe > bonf.haircut_sharpe
    (check,) = [c for c in res.checks() if c.name == "multiple_testing_haircut"]
    assert check.detail.startswith("max-T-adjusted p-value")
    assert res.to_dict()["haircut_method"] == "maxt"


def test_maxt_haircut_with_the_long_run_correlation():
    # 8 signals traded at 4 delays: lagged copies are uncorrelated bar by bar,
    # so the per-bar max-T counts 32 tests where there are about 8
    rng = np.random.default_rng(31)
    e = rng.normal(0.0, 0.01, size=(1_503, 8))
    e[:, 0] += 0.0012
    m = np.hstack([e[3 - lag : e.shape[0] - lag] for lag in range(4)])
    per_bar = audit_overfitting(m, haircut_method="maxt")
    long_run = audit_overfitting(m, haircut_method="maxt", trial_correlation="long_run")
    sharpes = m.mean(axis=0) / m.std(axis=0, ddof=1)
    expected = haircut_sharpe_ratios(
        sharpes, m.shape[0], method="maxt", correlation=long_run_correlation(m), seed=0
    )
    sel = long_run.selected
    assert long_run.haircut_adjusted_p_value == expected.adjusted_p_value[sel]
    assert long_run.haircut_adjusted_p_value < 0.7 * per_bar.haircut_adjusted_p_value
    assert long_run.to_dict()["trial_correlation"] == "long_run"
    check = next(c for c in long_run.checks() if c.name == "multiple_testing_haircut")
    assert "max-T (long-run correlation)" in check.detail
    with pytest.raises(ValueError, match="trial_correlation"):
        audit_overfitting(m, haircut_method="maxt", trial_correlation="kendall")  # type: ignore[arg-type]


def test_maxt_haircut_with_aligned_lagged_configurations():
    # 8 signals traded 0, 5, 10 and 15 bars late: the long-run kernel's
    # bandwidth is far shorter than 15 bars, so only alignment sees 8 tests,
    # and only then does the real edge of signal 0 pass at 5%
    rng = np.random.default_rng(32)
    e = rng.normal(0.0, 0.01, size=(1_515, 8))
    e[:, 0] += 0.0008
    m = np.hstack([e[15 - lag : e.shape[0] - lag] for lag in (0, 5, 10, 15)])
    unaligned = audit_overfitting(m, haircut_method="maxt", trial_correlation="long_run")
    aligned = audit_overfitting(
        m, haircut_method="maxt", trial_correlation="long_run", trial_max_lag=15
    )
    sharpes = m.mean(axis=0) / m.std(axis=0, ddof=1)
    expected = haircut_sharpe_ratios(
        sharpes,
        m.shape[0],
        method="maxt",
        correlation=long_run_correlation(m, max_lag=15),
        seed=0,
    )
    sel = aligned.selected
    assert aligned.haircut_adjusted_p_value == expected.adjusted_p_value[sel]
    assert aligned.haircut_adjusted_p_value < 0.05 <= unaligned.haircut_adjusted_p_value
    assert aligned.trial_max_lag == 15 and unaligned.trial_max_lag == 0
    assert aligned.to_dict()["trial_max_lag"] == 15
    check = next(c for c in aligned.checks() if c.name == "multiple_testing_haircut")
    assert check.grade == "pass"
    assert "max-T (long-run correlation, aligned up to 15 bars)" in check.detail


def test_trial_max_lag_is_validated(edge_trials):
    with pytest.raises(ValueError, match="trial_correlation='long_run'"):
        audit_overfitting(edge_trials, haircut_method="maxt", trial_max_lag=3)
    with pytest.raises(ValueError, match="trial_max_lag must be in"):
        audit_overfitting(
            edge_trials,
            haircut_method="maxt",
            trial_correlation="long_run",
            trial_max_lag=edge_trials.shape[0],
        )
    with pytest.raises(TypeError, match="trial_max_lag must be an integer"):
        audit_overfitting(edge_trials, trial_correlation="long_run", trial_max_lag=2.5)  # type: ignore[arg-type]


def test_maxt_haircut_cannot_count_missing_trials(edge_trials):
    with pytest.raises(ValueError, match="returns of every trial"):
        audit_overfitting(edge_trials, haircut_method="maxt", n_trials=500)
    eff = effective_number_of_trials(edge_trials)
    res = audit_overfitting(edge_trials, haircut_method="maxt", n_trials=eff)
    assert 0 <= res.haircut_adjusted_p_value <= 1


def test_stepdown_haircut_relaxes_a_selected_runner_up(shared_edge_trials):
    # One strong, independent configuration next to the correlated family: once
    # it is rejected, the family's runner-ups no longer compete with it.
    rng = np.random.default_rng(4)
    strong = 0.01 * (rng.standard_normal((shared_edge_trials.shape[0], 1)) + 4.0 / np.sqrt(252))
    m = np.hstack([strong, shared_edge_trials])
    sharpes = m.mean(0) / m.std(0, ddof=1)
    runner_up = int(np.argsort(-sharpes)[1])
    single = audit_overfitting(m, selected=runner_up, haircut_method="maxt")
    step = audit_overfitting(m, selected=runner_up, haircut_method="maxt_stepdown")
    assert step.haircut_adjusted_p_value < single.haircut_adjusted_p_value
    assert step.haircut_sharpe > single.haircut_sharpe
    (check,) = [c for c in step.checks() if c.name == "multiple_testing_haircut"]
    assert check.detail.startswith("step-down max-T-adjusted p-value")
    with pytest.raises(ValueError, match="'maxt_stepdown' needs the returns of every trial"):
        audit_overfitting(m, haircut_method="maxt_stepdown", n_trials=100)


def test_no_interval_by_default(edge_trials):
    audit = audit_overfitting(edge_trials)
    assert audit.sharpe_interval is None
    assert audit.to_dict()["sharpe_interval"] is None
    assert "interval" not in audit.summary()


@pytest.mark.parametrize("method", ["percentile", "studentized"])
def test_interval_of_the_selected_configuration(edge_trials, method):
    audit = audit_overfitting(edge_trials, interval=method, seed=5)
    ci = audit.sharpe_interval
    assert ci is not None
    assert ci == sharpe_confidence_interval(edge_trials[:, 3], method=method, seed=5)
    assert ci.lower < audit.sharpe < ci.upper
    assert f"95% interval (ann.)    : [{ci.lower * math.sqrt(252):.2f}, " in audit.summary()
    payload = json.loads(json.dumps(audit.to_dict()))
    assert payload["sharpe_interval"]["method"] == method
    assert payload["sharpe_interval"]["upper"] == pytest.approx(ci.upper)
    # The interval is reported, not graded.
    assert audit.checks() == audit_overfitting(edge_trials).checks()


def test_calibrated_interval_of_the_selected_configuration(edge_trials):
    year = edge_trials[:250]
    audit = audit_overfitting(year, interval="calibrated", seed=5)
    ci = audit.sharpe_interval
    assert ci is not None
    expected = sharpe_confidence_interval(
        year[:, audit.selected], method="studentized", block_length="calibrated", seed=5
    )
    assert ci == expected
    assert ci.block_length_choice == "calibrated"
    assert f"studentized (calibrated block length {ci.block_length:.0f})" in audit.summary()
    payload = json.loads(json.dumps(audit.to_dict()))
    assert payload["sharpe_interval"]["block_length_choice"] == "calibrated"


def test_interval_is_reproducible_with_the_default_seed(edge_trials):
    first = audit_overfitting(edge_trials, interval="percentile").sharpe_interval
    assert first == audit_overfitting(edge_trials, interval="percentile").sharpe_interval


def test_pandas_input(edge_trials):
    pd = pytest.importorskip("pandas")
    audit = audit_overfitting(pd.DataFrame(edge_trials))
    assert audit.selected == 3


@pytest.mark.parametrize(
    "data,kwargs",
    [
        (np.ones(10), {}),
        (np.ones((10, 1)), {}),
        (np.full((10, 3), np.nan), {}),
        (np.ones((10, 3)), {}),
        (np.random.default_rng(0).normal(size=(50, 3)), {"selected": 7}),
        (np.random.default_rng(0).normal(size=(50, 3)), {"interval": "basic"}),
        (np.random.default_rng(0).normal(size=(9, 3)), {"interval": "percentile"}),
    ],
)
def test_validation(data, kwargs):
    with pytest.raises(ValueError):
        audit_overfitting(data, **kwargs)


def test_bootstrap_maxt_haircut_in_the_audit(shared_edge_trials):
    res = audit_overfitting(shared_edge_trials, haircut_method="bootstrap_maxt", seed=2)
    expected = bootstrap_haircut_sharpe_ratios(shared_edge_trials, seed=2)
    assert res.haircut_adjusted_p_value == expected.adjusted_p_value[res.selected]
    assert res.haircut_sharpe == expected.haircut_sharpe[res.selected]
    (check,) = [c for c in res.checks() if c.name == "multiple_testing_haircut"]
    assert check.detail.startswith("bootstrap max-T-adjusted p-value")
    assert res.to_dict()["haircut_method"] == "bootstrap_maxt"
    # Same family, Gaussian model: close for normal i.i.d. returns.
    gauss = audit_overfitting(shared_edge_trials, haircut_method="maxt", standard_error="hac")
    assert res.haircut_adjusted_p_value == pytest.approx(gauss.haircut_adjusted_p_value, abs=0.01)


def test_bootstrap_stepdown_haircut_and_missing_trials(shared_edge_trials):
    sharpes = shared_edge_trials.mean(0) / shared_edge_trials.std(0, ddof=1)
    runner_up = int(np.argsort(-sharpes)[1])
    single = audit_overfitting(
        shared_edge_trials, selected=runner_up, haircut_method="bootstrap_maxt"
    )
    step = audit_overfitting(
        shared_edge_trials, selected=runner_up, haircut_method="bootstrap_maxt_stepdown"
    )
    assert step.haircut_adjusted_p_value <= single.haircut_adjusted_p_value
    (check,) = [c for c in step.checks() if c.name == "multiple_testing_haircut"]
    assert check.detail.startswith("bootstrap step-down max-T-adjusted p-value")
    with pytest.raises(ValueError, match="'bootstrap_maxt' needs the returns of every trial"):
        audit_overfitting(shared_edge_trials, haircut_method="bootstrap_maxt", n_trials=500)
