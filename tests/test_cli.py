import json
import subprocess
import sys

import numpy as np
import pytest

from backtest_audit import SlippageModel, __version__, audit_backtest, effective_number_of_trials
from backtest_audit.cli import main

ASSETS = ("AAA", "BBB", "CCC")


def write_csv(path, values, columns, dates=True):
    values = np.atleast_2d(values)
    lines = [("date," if dates else "") + ",".join(columns)]
    for i, row in enumerate(values):
        label = f"d{i:05d}," if dates else ""
        lines.append(label + ",".join(repr(float(x)) for x in row))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return str(path)


@pytest.fixture(scope="module")
def data():
    """Three assets with mild autocorrelation, traded on the sign of the last bar."""
    rng = np.random.default_rng(11)
    eps = rng.normal(0.0, 0.01, size=(2_000, 3))
    r = np.empty_like(eps)
    r[0] = eps[0]
    for t in range(1, r.shape[0]):
        r[t] = 0.1 * r[t - 1] + eps[t]
    w = np.sign(r) / 3
    trials = rng.normal(0.0, 0.01, size=(1_000, 20))
    trials[:, 7] += 0.0015
    return {"positions": w, "returns": r, "trials": trials}


@pytest.fixture
def files(tmp_path, data):
    return {
        "positions": write_csv(tmp_path / "pos.csv", data["positions"], ASSETS),
        "returns": write_csv(tmp_path / "ret.csv", data["returns"], ASSETS),
        "trials": write_csv(
            tmp_path / "trials.csv", data["trials"], [f"cfg{i}" for i in range(20)]
        ),
        "vol": write_csv(tmp_path / "vol.csv", [0.01, 0.02, 0.015], ASSETS, dates=False),
        "adv": write_csv(tmp_path / "adv.csv", [5e7, 2e8, 1e8], ASSETS, dates=False),
    }


def run(argv, capsys):
    code = main([str(a) for a in argv])
    out, err = capsys.readouterr()
    return code, out, err


def test_text_report_matches_python_api(files, data, capsys):
    code, out, _ = run(
        [
            "--trials",
            files["trials"],
            "--positions",
            files["positions"],
            "--returns",
            files["returns"],
        ],
        capsys,
    )
    expected = audit_backtest(
        trials=data["trials"], positions=data["positions"], returns=data["returns"]
    )
    assert out == expected.summary() + "\n"
    assert code == (1 if expected.grade == "fail" else 0)


@pytest.mark.parametrize(
    ("cost", "fail_on", "grade", "code"),
    [
        # the one-bar-lag signal trips the timing heuristic, so the best grade is WARN
        (1.0, "fail", "WARN", 0),
        (1.0, "warn", "WARN", 1),
        (40.0, "fail", "FAIL", 1),
        (40.0, "never", "FAIL", 0),
    ],
)
def test_exit_status_follows_grade(files, capsys, cost, fail_on, grade, code):
    argv = ["--positions", files["positions"], "--returns", files["returns"]]
    rc, out, _ = run([*argv, "--cost-bps", cost, "--fail-on", fail_on], capsys)
    assert out.startswith(f"Backtest audit: {grade}")
    assert rc == code


@pytest.mark.parametrize(
    ("name", "check"),
    [
        ("r.json", lambda s: json.loads(s)["sections"][0]["key"] == "overfitting"),
        ("r.html", lambda s: s.startswith("<!doctype html>") and "<script" not in s),
        ("r.md", lambda s: s.startswith("# Backtest audit: ")),
        ("r.txt", lambda s: s.startswith("Backtest audit: ")),
    ],
)
def test_output_format_from_extension(files, tmp_path, capsys, name, check):
    out_path = tmp_path / name
    code, out, err = run(["--trials", files["trials"], "-o", out_path], capsys)
    assert out == ""
    assert err.startswith(f"{out_path}: ")
    assert check(out_path.read_text(encoding="utf-8"))


def test_explicit_format_wins(files, capsys):
    _, out, _ = run(["--trials", files["trials"], "--format", "json"], capsys)
    assert json.loads(out)["grade"] in ("pass", "warn", "fail")


def test_selected_by_name_or_number(files, data, capsys):
    _, by_name, _ = run(["--trials", files["trials"], "--selected", "cfg3", "-f", "json"], capsys)
    _, by_num, _ = run(["--trials", files["trials"], "--selected", "3", "-f", "json"], capsys)
    assert by_name == by_num
    expected = audit_backtest(trials=data["trials"], selected=3).to_dict()
    assert json.loads(by_name) == json.loads(json.dumps(expected))


def test_returns_columns_are_reordered(files, data, tmp_path, capsys):
    shuffled = write_csv(tmp_path / "shuffled.csv", data["returns"][:, ::-1], ASSETS[::-1])
    argv = ["--positions", files["positions"], "-f", "json"]
    _, a, _ = run([*argv, "--returns", files["returns"]], capsys)
    _, b, _ = run([*argv, "--returns", shuffled], capsys)
    assert a == b


def test_capacity_from_per_asset_files(files, data, capsys):
    argv = ["--positions", files["positions"], "--returns", files["returns"], "-f", "json"]
    argv += ["--capital", "1e6", "--volatility", files["vol"], "--dollar-volume", files["adv"]]
    argv += ["--fee-bps", "0.5", "--spread-bps", "4"]
    _, out, _ = run(argv, capsys)
    model = SlippageModel(
        fixed_bps=0.5,
        spread=4e-4,
        volatility=np.array([0.01, 0.02, 0.015]),
        dollar_volume=np.array([5e7, 2e8, 1e8]),
    )
    expected = audit_backtest(
        positions=data["positions"], returns=data["returns"], slippage=model, capital=1e6
    )
    got = json.loads(out)
    assert got == json.loads(json.dumps(expected.to_dict()))
    assert got["sections"][-1]["key"] == "capacity"


def test_capacity_with_decaying_impact(files, data, capsys):
    argv = ["--positions", files["positions"], "--returns", files["returns"], "-f", "json"]
    argv += ["--capital", "1e6", "--volatility", files["vol"], "--dollar-volume", files["adv"]]
    _, out, _ = run([*argv, "--impact-half-life", "5"], capsys)
    model = SlippageModel(
        volatility=np.array([0.01, 0.02, 0.015]),
        dollar_volume=np.array([5e7, 2e8, 1e8]),
        impact_half_life=5.0,
    )
    expected = audit_backtest(
        positions=data["positions"], returns=data["returns"], slippage=model, capital=1e6
    )
    assert json.loads(out) == json.loads(json.dumps(expected.to_dict()))
    assert json.loads(out)["capacity"]["impact_half_life"] == 5.0
    _, one_bar, _ = run(argv, capsys)
    assert json.loads(one_bar)["capacity"]["impact_half_life"] is None


def test_capacity_with_market_data_errors(files, data, capsys):
    argv = ["--positions", files["positions"], "--returns", files["returns"], "-f", "json"]
    argv += ["--capital", "1e6", "--volatility", files["vol"], "--dollar-volume", files["adv"]]
    _, out, _ = run([*argv, "--volatility-error", "0.2", "--volume-error", "0.5"], capsys)
    model = SlippageModel(
        volatility=np.array([0.01, 0.02, 0.015]), dollar_volume=np.array([5e7, 2e8, 1e8])
    )
    expected = audit_backtest(
        positions=data["positions"],
        returns=data["returns"],
        slippage=model,
        capital=1e6,
        volatility_error=0.2,
        volume_error=0.5,
    )
    assert json.loads(out) == json.loads(json.dumps(expected.to_dict()))
    capacity = next(s for s in json.loads(out)["sections"] if s["key"] == "capacity")
    assert "market_data_error" in [c["name"] for c in capacity["checks"]]
    _, plain, _ = run(argv, capsys)
    assert json.loads(plain)["capacity_uncertainty"] is None


def test_capacity_with_power_law_impact(files, data, capsys):
    argv = ["--positions", files["positions"], "--returns", files["returns"], "-f", "json"]
    argv += ["--capital", "1e6", "--volatility", files["vol"], "--dollar-volume", files["adv"]]
    _, out, _ = run([*argv, "--impact-decay-exponent", "0.5"], capsys)
    model = SlippageModel(
        volatility=np.array([0.01, 0.02, 0.015]),
        dollar_volume=np.array([5e7, 2e8, 1e8]),
        impact_decay_exponent=0.5,
    )
    expected = audit_backtest(
        positions=data["positions"], returns=data["returns"], slippage=model, capital=1e6
    )
    assert json.loads(out) == json.loads(json.dumps(expected.to_dict()))
    assert json.loads(out)["capacity"]["impact_decay_exponent"] == 0.5


def test_blank_returns_for_an_unlisted_asset(files, data, tmp_path, capsys):
    w = data["positions"].copy()
    w[1_500:, 2] = 0.0
    lines = ["date," + ",".join(ASSETS)]
    for i, row in enumerate(data["returns"]):
        cells = [repr(float(x)) for x in row]
        if i > 1_500:
            cells[2] = ""
        lines.append(f"d{i:05d}," + ",".join(cells))
    (tmp_path / "gaps.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    pos = write_csv(tmp_path / "pos_gaps.csv", w, ASSETS)

    code, out, err = run(["--positions", pos, "--returns", tmp_path / "gaps.csv"], capsys)
    assert code in (0, 1), err
    r = data["returns"].copy()
    r[1_501:, 2] = 0.0
    assert out == audit_backtest(positions=w, returns=r).summary() + "\n"


def test_misaligned_rows_are_an_error(files, data, tmp_path, capsys):
    short = write_csv(tmp_path / "short.csv", data["returns"][1:], ASSETS)
    code, out, err = run(["--positions", files["positions"], "--returns", short], capsys)
    assert code == 2 and out == ""
    assert "has 1999 rows but" in err


def test_unknown_selected_column(files, capsys):
    code, _, err = run(["--trials", files["trials"], "--selected", "best"], capsys)
    assert code == 2
    assert err.strip().endswith("no column 'best'")


def test_unreadable_file(tmp_path, capsys):
    code, _, err = run(["--universe", tmp_path / "missing.csv"], capsys)
    assert code == 2
    assert "cannot read" in err and "missing.csv" in err


@pytest.mark.parametrize("jobs", ["2", "-1"])
def test_jobs_do_not_change_the_report(files, capsys, jobs):
    code, out, _ = run(["--trials", files["trials"]], capsys)
    code_j, out_j, _ = run(["--trials", files["trials"], "--jobs", jobs], capsys)
    assert (code_j, out_j) == (code, out)


def test_hac_standard_error_matches_python_api(files, data, capsys):
    code, out, _ = run(
        ["--trials", files["trials"], "--standard-error", "hac", "-f", "markdown"], capsys
    )
    expected = audit_backtest(trials=data["trials"], standard_error="hac")
    assert out == expected.to_markdown()
    assert "HAC Sharpe-ratio standard errors" in out
    assert "the haircut use the HAC error" in out


def test_hac_bandwidth_matches_python_api(files, data, capsys):
    argv = ["--trials", files["trials"], "--standard-error", "hac", "--hac-bandwidth"]
    code, out, _ = run([*argv, "newey_west", "-f", "json"], capsys)
    expected = audit_backtest(
        trials=data["trials"], standard_error="hac", hac_bandwidth="newey_west"
    )
    assert code == 0
    d = json.loads(out)
    assert d == json.loads(json.dumps(expected.to_dict()))
    assert d["overfitting"]["hac_bandwidth"] == "newey_west"


def test_hac_bandwidth_needs_a_hac_error(files, capsys):
    argv = ["--positions", files["positions"], "--returns", files["returns"]]
    with pytest.raises(SystemExit) as exc:
        run([*argv, "--hac-bandwidth", "newey_west"], capsys)
    assert exc.value.code == 2
    assert "--hac-bandwidth is used with --trials" in capsys.readouterr().err


@pytest.mark.parametrize("fmt", ["text", "markdown"])
def test_interval_matches_python_api(files, data, capsys, fmt):
    argv = ["--trials", files["trials"], "--interval", "studentized", "--seed", "4", "-f", fmt]
    _, out, _ = run(argv, capsys)
    expected = audit_backtest(trials=data["trials"], interval="studentized", seed=4)
    assert out == (expected.summary() + "\n" if fmt == "text" else expected.to_markdown())
    assert "studentized bootstrap interval" in out


def test_calibrated_interval_matches_python_api(files, data, capsys):
    argv = ["--trials", files["trials"], "--interval", "calibrated", "--seed", "4"]
    _, out, _ = run(argv, capsys)
    expected = audit_backtest(trials=data["trials"], interval="calibrated", seed=4)
    assert out == expected.summary() + "\n"
    assert "studentized (calibrated block length " in out


@pytest.mark.parametrize("fmt", ["text", "markdown"])
def test_effective_trials_match_python_api(files, data, capsys, fmt):
    argv = ["--trials", files["trials"], "--effective-trials", "--seed", "3", "-f", fmt]
    _, out, _ = run(argv, capsys)
    eff = effective_number_of_trials(data["trials"], seed=3)
    expected = audit_backtest(trials=data["trials"], n_trials=eff)
    assert out == (expected.summary() + "\n" if fmt == "text" else expected.to_markdown())
    assert f"{eff.n_effective:.1f} effective" in out
    if fmt == "markdown":
        assert f"| {eff.n_effective:.1f} of 20 |" in out
        assert "DSR benchmark from the correlation of the trials" in out


def test_effective_trials_in_json(files, capsys):
    _, out, _ = run(["--trials", files["trials"], "--effective-trials", "-f", "json"], capsys)
    eff = json.loads(out)["overfitting"]["effective_trials"]
    assert eff["n_trials"] == 20 and 15 < eff["n_effective"] < 21


def test_maxt_haircut_matches_python_api(files, data, capsys):
    argv = ["--trials", files["trials"], "--haircut-method", "maxt", "--seed", "5"]
    _, out, _ = run(argv, capsys)
    expected = audit_backtest(trials=data["trials"], haircut_method="maxt", seed=5)
    assert out == expected.summary() + "\n"
    assert "max-T-adjusted p-value" in out


def test_long_run_trial_correlation_matches_python_api(files, data, capsys):
    argv = ["--trials", files["trials"], "--haircut-method", "maxt", "--effective-trials"]
    _, out, _ = run([*argv, "--trial-correlation", "long_run", "-f", "json"], capsys)
    eff = effective_number_of_trials(data["trials"], correlation="long_run")
    expected = audit_backtest(
        trials=data["trials"], n_trials=eff, haircut_method="maxt", trial_correlation="long_run"
    )
    assert json.loads(out) == json.loads(json.dumps(expected.to_dict()))
    over = json.loads(out)["overfitting"]
    assert over["trial_correlation"] == "long_run"
    assert over["effective_trials"]["correlation"] == "long_run"
    _, md, _ = run([*argv, "--trial-correlation", "long_run", "-f", "markdown"], capsys)
    assert "Effective number of trials (mean long-run correlation" in md
    assert "DSR benchmark from the long-run correlation of the trials" in md


def test_trial_max_lag_matches_python_api(files, data, capsys):
    argv = ["--trials", files["trials"], "--haircut-method", "maxt", "--effective-trials"]
    argv += ["--trial-correlation", "long_run", "--trial-max-lag", "3", "-f", "json"]
    _, out, _ = run(argv, capsys)
    eff = effective_number_of_trials(data["trials"], correlation="long_run", max_lag=3)
    expected = audit_backtest(
        trials=data["trials"],
        n_trials=eff,
        haircut_method="maxt",
        trial_correlation="long_run",
        trial_max_lag=3,
    )
    assert json.loads(out) == json.loads(json.dumps(expected.to_dict()))
    over = json.loads(out)["overfitting"]
    assert over["trial_max_lag"] == 3 and over["effective_trials"]["max_lag"] == 3


def test_trial_max_lag_needs_the_long_run_correlation(files, capsys):
    with pytest.raises(SystemExit):
        main(["--trials", files["trials"], "--haircut-method", "maxt", "--trial-max-lag", "3"])
    assert "--trial-max-lag needs --trial-correlation long_run" in capsys.readouterr().err


def test_trial_max_lag_out_of_range_is_a_clean_error(files, capsys):
    argv = ["--trials", files["trials"], "--haircut-method", "maxt"]
    argv += ["--trial-correlation", "long_run", "--trial-max-lag", "100000"]
    code, _, err = run(argv, capsys)
    assert code == 2 and "trial_max_lag must be in [0, T / 2)" in err


def test_trial_correlation_needs_a_method_that_uses_it(files, capsys):
    with pytest.raises(SystemExit):
        main(["--trials", files["trials"], "--trial-correlation", "long_run"])
    assert "--trial-correlation is used by" in capsys.readouterr().err


def test_maxt_haircut_rejects_missing_trials(files, capsys):
    argv = ["--trials", files["trials"], "--haircut-method", "maxt", "--n-trials", "50"]
    code, _, err = run(argv, capsys)
    assert code == 2 and "returns of every trial" in err


def test_stepdown_maxt_haircut_matches_python_api(files, data, capsys):
    argv = ["--trials", files["trials"], "--haircut-method", "maxt_stepdown", "--selected", "3"]
    _, out, _ = run(argv, capsys)
    expected = audit_backtest(trials=data["trials"], selected=3, haircut_method="maxt_stepdown")
    assert out == expected.summary() + "\n"
    assert "step-down max-T-adjusted p-value" in out


def test_bootstrap_maxt_haircut_matches_python_api(files, data, capsys):
    argv = ["--trials", files["trials"], "--haircut-method", "bootstrap_maxt", "--seed", "5"]
    _, out, _ = run(argv, capsys)
    expected = audit_backtest(trials=data["trials"], haircut_method="bootstrap_maxt", seed=5)
    assert out == expected.summary() + "\n"
    assert "bootstrap max-T-adjusted p-value" in out


def _cpcv_paths():
    rng = np.random.default_rng(12)
    common = rng.normal(0.0, 0.01, size=(600, 1))
    return common + rng.normal(0.0, 0.003, size=(600, 5)) + 0.0008


@pytest.mark.parametrize("fmt", ["text", "markdown", "json"])
def test_cpcv_paths_match_python_api(tmp_path, capsys, fmt):
    m = _cpcv_paths()
    path = write_csv(tmp_path / "paths.csv", m, [f"path{i}" for i in range(5)])
    code, out, _ = run(["--cpcv-paths", path, "-f", fmt], capsys)
    expected = audit_backtest(cpcv_paths=m)
    assert code == (1 if expected.grade == "fail" else 0)
    if fmt == "json":
        assert json.loads(out) == json.loads(json.dumps(expected.to_dict()))
    elif fmt == "markdown":
        assert out == expected.to_markdown()
    else:
        assert out == expected.summary() + "\n"
        assert "Cross-validated model (CPCV)" in out


def test_cpcv_paths_with_trials_and_hac(files, data, tmp_path, capsys):
    m = _cpcv_paths()
    path = write_csv(tmp_path / "paths.csv", m, [f"p{i}" for i in range(5)], dates=False)
    argv = ["--trials", files["trials"], "--cpcv-paths", path, "--standard-error", "hac"]
    code, out, _ = run([*argv, "-f", "json"], capsys)
    expected = audit_backtest(trials=data["trials"], cpcv_paths=m, standard_error="hac")
    d = json.loads(out)
    assert [s["key"] for s in d["sections"]] == ["overfitting", "cpcv"]
    assert d["cpcv"]["psr"] == pytest.approx(expected.cpcv.psr)
    assert d["cpcv"]["standard_error"] == "hac"


def test_cpcv_paths_with_missing_cells_name_the_file(tmp_path, capsys):
    m = _cpcv_paths()
    m[10, 2] = np.nan
    path = write_csv(tmp_path / "paths.csv", m, [f"p{i}" for i in range(5)])
    code, _, err = run(["--cpcv-paths", path], capsys)
    assert code == 2
    assert "paths.csv" in err and "NaN" in err


def test_no_interval_without_the_option(files, capsys):
    _, out, _ = run(["--trials", files["trials"], "-f", "json"], capsys)
    assert json.loads(out)["overfitting"]["sharpe_interval"] is None


def test_bad_jobs_value_exits_2(files, capsys):
    code, _, err = run(["--trials", files["trials"], "--jobs", "0"], capsys)
    assert code == 2 and "n_jobs" in err


def test_library_validation_errors_exit_2(files, capsys):
    code, _, err = run(["--trials", files["trials"], "--n-trials", "0"], capsys)
    assert code == 2 and err.startswith("backtest-audit: error: ")


@pytest.mark.parametrize(
    "argv",
    [
        [],
        ["--positions", "p.csv"],
        ["--trials", "t.csv", "--capital", "1e6"],
        ["--positions", "p.csv", "--returns", "r.csv", "--capital", "1e6"],
        ["--positions", "p.csv", "--returns", "r.csv", "--volatility", "v.csv"],
        ["--positions", "p.csv", "--returns", "r.csv", "--impact-half-life", "5"],
        [
            "--positions",
            "p.csv",
            "--returns",
            "r.csv",
            "--capital",
            "1e6",
            "--volatility",
            "v.csv",
            "--dollar-volume",
            "a.csv",
            "--impact-half-life",
            "0",
        ],
        ["--positions", "p.csv", "--returns", "r.csv", "--impact-decay-exponent", "0.5"],
        [
            "--positions",
            "p.csv",
            "--returns",
            "r.csv",
            "--capital",
            "1e6",
            "--volatility",
            "v.csv",
            "--dollar-volume",
            "a.csv",
            "--impact-decay-exponent",
            "-1",
        ],
        [
            "--positions",
            "p.csv",
            "--returns",
            "r.csv",
            "--capital",
            "1e6",
            "--volatility",
            "v.csv",
            "--dollar-volume",
            "a.csv",
            "--impact-half-life",
            "5",
            "--impact-decay-exponent",
            "0.5",
        ],
        ["--positions", "p.csv", "--returns", "r.csv", "--volume-error", "0.5"],
        [
            "--positions",
            "p.csv",
            "--returns",
            "r.csv",
            "--capital",
            "1e6",
            "--volatility",
            "v.csv",
            "--dollar-volume",
            "a.csv",
            "--volatility-error",
            "-0.1",
        ],
        ["--universe", "u.csv", "--selected", "0"],
        ["--universe", "u.csv", "--effective-trials"],
        ["--trials", "t.csv", "--n-trials", "5", "--effective-trials"],
    ],
)
def test_usage_errors(argv, capsys):
    with pytest.raises(SystemExit) as exc:
        main(argv)
    assert exc.value.code == 2
    assert "backtest-audit: error:" in capsys.readouterr().err


def test_module_entry_point():
    res = subprocess.run(
        [sys.executable, "-m", "backtest_audit", "--version"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert res.stdout.strip() == f"backtest-audit {__version__}"
