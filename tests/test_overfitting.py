import json
import math

import numpy as np
import pytest

from backtest_audit import audit_overfitting
from backtest_audit.overfitting import Thresholds
from backtest_audit.sharpe import deflated_sharpe_ratio_from_trials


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
    assert len(payload["checks"]) == 4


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
    ],
)
def test_validation(data, kwargs):
    with pytest.raises(ValueError):
        audit_overfitting(data, **kwargs)
