"""End-to-end run of the bundled example in ``examples/`` through the command line."""

import importlib.util
import json
import re
import shlex
from html.parser import HTMLParser
from pathlib import Path

import numpy as np
import pytest

from backtest_audit.cli import main
from backtest_audit.readers import read_table

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"
DATA = EXAMPLES / "data"
README = (ROOT / "README.md").read_text(encoding="utf-8")

# File name -> decimals the generator prints, which bounds the regeneration error.
FILES = {
    "trials.csv": 7,
    "returns.csv": 6,
    "positions.csv": 6,
    "prices.csv": 2,
    "volatility.csv": 4,
    "dollar_volume.csv": 0,
}


def _readme_example() -> tuple[list[str], str]:
    """Arguments of the README's end-to-end command and the output shown under it."""
    section = README.split("### End-to-end example", 1)[1]
    command = re.search(r"```bash\n(.*?)```", section, flags=re.S)
    output = re.search(r"```text\n(.*?)```", section, flags=re.S)
    assert command and output
    argv = shlex.split(command.group(1).replace("\\\n", " "))
    assert argv[0] == "backtest-audit"
    return argv[1:], output.group(1)


@pytest.fixture
def at_root(monkeypatch):
    monkeypatch.chdir(ROOT)


def _generator():
    spec = importlib.util.spec_from_file_location("make_example", EXAMPLES / "make_example.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_committed_data_matches_its_generator(tmp_path):
    _generator().write(tmp_path)
    for name, decimals in FILES.items():
        committed, fresh = read_table(DATA / name), read_table(tmp_path / name)
        assert committed.columns == fresh.columns, name
        assert committed.index == fresh.index, name
        np.testing.assert_allclose(
            committed.values,
            fresh.values,
            rtol=0,
            atol=1.01 * 10.0**-decimals,
            equal_nan=True,
            err_msg=name,
        )


def test_example_universe_changes_over_time():
    prices = read_table(DATA / "prices.csv").values
    listed = ~np.isnan(prices)
    assert not listed[0].all() and not listed[-1].all()
    returns = read_table(DATA / "returns.csv").values
    np.testing.assert_array_equal(np.isnan(returns), ~listed)


def test_readme_output_is_what_the_command_prints(at_root, capsys):
    argv, shown = _readme_example()
    code = main(argv)
    out, err = capsys.readouterr()
    assert err == ""
    assert out == shown
    assert code == 1  # the overall grade is FAIL


def test_every_section_runs_with_the_expected_grade(at_root, capsys):
    argv, _ = _readme_example()
    main([*argv, "-f", "json"])
    report = json.loads(capsys.readouterr().out)
    grades = {s["key"]: s["grade"] for s in report["sections"]}
    assert grades == {
        "overfitting": "fail",
        "timing": "pass",
        "survivorship": "pass",
        "costs": "pass",
        "capacity": "warn",
    }
    assert report["grade"] == "fail"


class _Tags(HTMLParser):
    def __init__(self):
        super().__init__()
        self.tags: list[str] = []

    def handle_starttag(self, tag, attrs):
        self.tags.append(tag)


def test_html_report_file(at_root, tmp_path, capsys):
    argv, _ = _readme_example()
    out = tmp_path / "audit.html"
    code = main([*argv, "-o", str(out), "--fail-on", "never"])
    assert code == 0
    assert capsys.readouterr().err.strip() == f"{out}: FAIL"
    html = out.read_text(encoding="utf-8")
    parser = _Tags()
    parser.feed(html)
    assert "script" not in parser.tags and "link" not in parser.tags
    for title in ("Overfitting", "Execution timing", "Universe survivorship", "Capacity"):
        assert title in html
