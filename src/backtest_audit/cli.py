"""``backtest-audit`` command: run :func:`audit_backtest` on files.

Each input file is a table with one row per bar and one column per asset or
trial configuration (see :mod:`backtest_audit.readers`). The report goes to
stdout or ``--output``; the exit status reflects the grade so the command can
gate a research pipeline:

* ``0`` - the overall grade is better than ``--fail-on``
* ``1`` - the overall grade is at or worse than ``--fail-on``
* ``2`` - bad arguments or unreadable input
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from backtest_audit import __version__
from backtest_audit.cpcv import CPCVPaths
from backtest_audit.overfitting import _SEVERITY
from backtest_audit.readers import Table, read_table
from backtest_audit.report import AuditReport, audit_backtest
from backtest_audit.slippage import SlippageModel
from backtest_audit.trials import EffectiveTrials, effective_number_of_trials

__all__ = ["main"]

_FORMATS = ("text", "markdown", "html", "json")
_SUFFIX_FORMAT = {
    ".md": "markdown",
    ".markdown": "markdown",
    ".html": "html",
    ".htm": "html",
    ".json": "json",
}


class InputError(Exception):
    """A problem with the user's files or options, reported without a traceback."""


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="backtest-audit",
        description=(
            "Audit a backtest for overfitting, cross-validated model paths, look-ahead "
            "timing, survivorship, transaction costs and capacity. Every check whose inputs "
            "are given is run."
        ),
        epilog=(
            "Files are CSV or Parquet with one row per bar (optionally labelled by a first "
            "date column) and one column per asset, trial or CPCV path. Exit status: 0 below the "
            "--fail-on grade, 1 at or above it, 2 on bad input."
        ),
    )
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")

    g = p.add_argument_group("overfitting")
    g.add_argument("--trials", metavar="FILE", help="returns of every configuration tried")
    g.add_argument(
        "--selected",
        metavar="COLUMN",
        help="configuration you intend to trade, by column name or 0-based number "
        "(default: best in-sample Sharpe ratio)",
    )
    n_trials = g.add_mutually_exclusive_group()
    n_trials.add_argument(
        "--n-trials",
        type=int,
        metavar="N",
        help="number of trials for the DSR and the haircut, e.g. to count configurations "
        "missing from --trials (default: number of columns)",
    )
    n_trials.add_argument(
        "--effective-trials",
        action="store_true",
        help="deflate the Sharpe ratio against the expected maximum of the correlated "
        "configurations instead of N independent ones",
    )
    g.add_argument(
        "--haircut-method",
        choices=(
            "bonferroni",
            "sidak",
            "holm",
            "bh",
            "bhy",
            "maxt",
            "maxt_stepdown",
            "bootstrap_maxt",
            "bootstrap_maxt_stepdown",
        ),
        default="bhy",
        help="p-value adjustment for the Sharpe-ratio haircut; maxt is a family-wise "
        "adjustment simulated from the correlation of the configurations, "
        "maxt_stepdown its step-down version for a --selected runner-up; the "
        "bootstrap_ versions resample the returns instead, for fat tails and "
        "serial dependence (default: %(default)s)",
    )
    g.add_argument(
        "--trial-correlation",
        choices=("returns", "long_run"),
        default="returns",
        help="correlation of the configurations for --effective-trials and the maxt "
        "haircuts; long_run also sees autocorrelated and lagged configurations, such as "
        "one signal traded at several delays (default: %(default)s)",
    )
    g.add_argument(
        "--trial-max-lag",
        type=int,
        default=0,
        metavar="K",
        help="with --trial-correlation long_run, line up configurations that are copies "
        "of each other up to K bars apart first, so one signal traded at several delays "
        "counts as about one trial (default: %(default)s)",
    )
    g.add_argument(
        "--standard-error",
        choices=("iid", "hac"),
        default="iid",
        help="Sharpe-ratio standard error for PSR, DSR, MinTRL, the haircut and the CPCV "
        "ensemble; use hac for autocorrelated returns such as overlapping holding periods "
        "(default: %(default)s)",
    )
    g.add_argument(
        "--hac-bandwidth",
        choices=("andrews", "newey_west"),
        default="andrews",
        help="bandwidth rule of the HAC standard errors; newey_west also sees persistent "
        "volatility, for large per-period Sharpe ratios on 1,000 bars or more "
        "(default: %(default)s)",
    )
    g.add_argument(
        "--interval",
        choices=("percentile", "studentized", "calibrated"),
        help="also report a 95%% block-bootstrap interval of the selected Sharpe ratio; "
        "studentized covers better on short or autocorrelated series, calibrated is "
        "studentized with a block length chosen by simulation, slower (default: none)",
    )
    g.add_argument(
        "--seed",
        type=int,
        default=0,
        help="seed for the interval's resamples and the effective-trials and max-T "
        "simulations (default: %(default)s)",
    )
    g.add_argument(
        "-j",
        "--jobs",
        type=int,
        default=1,
        metavar="N",
        help="threads for the PBO computation, -1 for every CPU (default: %(default)s)",
    )

    g = p.add_argument_group("cross-validated model")
    g.add_argument(
        "--cpcv-paths",
        metavar="FILE",
        help="returns of each combinatorial purged cross-validation path, one column per "
        "path (CPCVPaths.returns)",
    )

    g = p.add_argument_group("strategy (timing and cost sections)")
    g.add_argument("--positions", metavar="FILE", help="weights decided at the close of each bar")
    g.add_argument("--returns", metavar="FILE", help="asset returns over each bar")
    g.add_argument(
        "--cost-bps",
        type=float,
        default=5.0,
        metavar="BPS",
        help="one-way cost you expect to pay (default: %(default)s)",
    )

    g = p.add_argument_group("capacity (needs --positions and --returns)")
    g.add_argument("--capital", type=float, metavar="AMOUNT", help="capital you plan to deploy")
    g.add_argument(
        "--volatility",
        metavar="FILE",
        help="per-bar return volatility per asset: one row, or one row per bar",
    )
    g.add_argument(
        "--dollar-volume",
        metavar="FILE",
        help="traded value per bar per asset, same layout as --volatility",
    )
    g.add_argument("--fee-bps", type=float, default=0.0, metavar="BPS", help="commission and fees")
    g.add_argument(
        "--spread-bps", type=float, default=0.0, metavar="BPS", help="quoted bid-ask spread"
    )
    g.add_argument(
        "--impact-coef",
        type=float,
        default=1.0,
        metavar="Y",
        help="square-root impact coefficient (default: %(default)s)",
    )
    g.add_argument(
        "--impact-half-life",
        type=float,
        metavar="BARS",
        help="let the impact of a trade decay by half every BARS bars instead of vanishing "
        "by the next bar, so later trades are executed against what is left of it",
    )
    g.add_argument(
        "--impact-decay-exponent",
        type=float,
        metavar="GAMMA",
        help="let the impact of a trade decay like (1 + lag) ** -GAMMA instead (power-law "
        "propagator); not combined with --impact-half-life",
    )
    g.add_argument(
        "--volatility-error",
        type=float,
        default=0.0,
        metavar="SD",
        help="log standard deviation of each asset's error in --volatility; with "
        "--volume-error, the capacity section checks the capital across draws of such errors",
    )
    g.add_argument(
        "--volume-error",
        type=float,
        default=0.0,
        metavar="SD",
        help="log standard deviation of each asset's error in --dollar-volume",
    )

    g = p.add_argument_group("universe")
    g.add_argument(
        "--universe", metavar="FILE", help="price panel, empty where an asset is not listed"
    )

    g = p.add_argument_group("output")
    g.add_argument(
        "--periods-per-year",
        type=float,
        default=252.0,
        metavar="N",
        help="bars per year (default: %(default)s)",
    )
    g.add_argument(
        "-f",
        "--format",
        choices=_FORMATS,
        help="report format (default: from the --output extension, else text)",
    )
    g.add_argument("-o", "--output", metavar="FILE", help="write the report here, not stdout")
    g.add_argument("--title", default="Backtest audit", help="title of the HTML report")
    g.add_argument(
        "--fail-on",
        choices=("warn", "fail", "never"),
        default="fail",
        help="exit with status 1 when the overall grade is at least this (default: %(default)s)",
    )
    return p


def _read(path: str) -> Table:
    try:
        return read_table(path)
    except OSError as e:
        raise InputError(f"cannot read {path}: {e.strerror or e}") from None
    except (ValueError, ImportError) as e:
        raise InputError(str(e)) from None


def _aligned(path: str, like: Table, *, allow_single_row: bool = False) -> Table:
    table = _read(path)
    try:
        return table.aligned_to(like, check_rows=not (allow_single_row and table.shape[0] == 1))
    except ValueError as e:
        raise InputError(str(e)) from None


def _selected(trials: Table, key: str | None) -> int | None:
    if key is None:
        return None
    try:
        return trials.column(key)
    except KeyError as e:
        raise InputError(e.args[0]) from None


def _inputs(args: argparse.Namespace, parser: argparse.ArgumentParser) -> dict[str, Any]:
    if (args.positions is None) != (args.returns is None):
        parser.error("--positions and --returns must be given together")
    if all(a is None for a in (args.trials, args.cpcv_paths, args.positions, args.universe)):
        parser.error(
            "nothing to audit: give --trials, --cpcv-paths, --positions/--returns or --universe"
        )
    trial_options = (args.selected, args.n_trials, args.effective_trials or None)
    if args.trials is None and any(o is not None for o in trial_options):
        parser.error("--selected, --n-trials and --effective-trials need --trials")
    uses_correlation = args.effective_trials or args.haircut_method in ("maxt", "maxt_stepdown")
    if args.trial_correlation != "returns" and not uses_correlation:
        parser.error(
            "--trial-correlation is used by --effective-trials and the maxt and "
            "maxt_stepdown haircuts only"
        )
    if args.trial_max_lag != 0 and args.trial_correlation != "long_run":
        parser.error("--trial-max-lag needs --trial-correlation long_run")
    hac_cpcv = args.cpcv_paths is not None and args.standard_error == "hac"
    if args.hac_bandwidth != "andrews" and args.trials is None and not hac_cpcv:
        parser.error(
            "--hac-bandwidth is used with --trials, or with --cpcv-paths and --standard-error hac"
        )
    market = (args.volatility, args.dollar_volume)
    if args.capital is not None:
        if args.positions is None:
            parser.error("--capital needs --positions and --returns")
        if None in market:
            parser.error("--capital needs --volatility and --dollar-volume for market impact")
    elif any(m is not None for m in market):
        parser.error("--volatility and --dollar-volume are only used with --capital")
    h = args.impact_half_life
    if h is not None:
        if args.capital is None:
            parser.error("--impact-half-life is only used with --capital")
        if not (math.isfinite(h) and h > 0):
            parser.error(f"--impact-half-life must be a positive number of bars, got {h:g}")
    gamma = args.impact_decay_exponent
    if gamma is not None:
        if args.capital is None:
            parser.error("--impact-decay-exponent is only used with --capital")
        if not (math.isfinite(gamma) and gamma > 0):
            parser.error(f"--impact-decay-exponent must be a positive number, got {gamma:g}")
        if h is not None:
            parser.error("give --impact-half-life or --impact-decay-exponent, not both")
    for flag, err in (
        ("--volatility-error", args.volatility_error),
        ("--volume-error", args.volume_error),
    ):
        if not (math.isfinite(err) and err >= 0):
            parser.error(f"{flag} must be a non-negative number, got {err:g}")
        if err > 0 and args.capital is None:
            parser.error(f"{flag} is only used with --capital")

    kw: dict[str, Any] = {}
    if args.trials is not None:
        trials = _read(args.trials)
        n: int | EffectiveTrials | None = args.n_trials
        if args.effective_trials:
            try:
                n = effective_number_of_trials(
                    trials.values,
                    seed=args.seed,
                    correlation=args.trial_correlation,
                    max_lag=args.trial_max_lag,
                )
            except ValueError as e:
                raise InputError(f"{args.trials}: {e}") from None
        kw.update(trials=trials.values, selected=_selected(trials, args.selected), n_trials=n)
    if args.cpcv_paths is not None:
        try:
            kw["cpcv_paths"] = CPCVPaths.from_returns(_read(args.cpcv_paths).values)
        except ValueError as e:
            raise InputError(f"{args.cpcv_paths}: {e}") from None
    if args.positions is not None:
        positions = _read(args.positions)
        kw.update(positions=positions.values, returns=_aligned(args.returns, positions).values)
        if args.capital is not None:
            kw["slippage"] = SlippageModel(
                fixed_bps=args.fee_bps,
                spread=args.spread_bps * 1e-4,
                volatility=_aligned(args.volatility, positions, allow_single_row=True).values,
                dollar_volume=_aligned(args.dollar_volume, positions, allow_single_row=True).values,
                impact_coef=args.impact_coef,
                impact_half_life=args.impact_half_life,
                impact_decay_exponent=args.impact_decay_exponent,
            )
            kw["capital"] = args.capital
            kw["volatility_error"] = args.volatility_error
            kw["volume_error"] = args.volume_error
    if args.universe is not None:
        kw["universe"] = _read(args.universe).values
    return kw


def _render(report: AuditReport, fmt: str, title: str) -> str:
    if fmt == "markdown":
        return report.to_markdown()
    if fmt == "html":
        return report.to_html(title=title)
    if fmt == "json":
        return json.dumps(report.to_dict(), indent=2, allow_nan=False) + "\n"
    return report.summary() + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command line; returns the exit status."""
    parser = _parser()
    args = parser.parse_args(argv)
    fmt = args.format or (
        _SUFFIX_FORMAT.get(Path(args.output).suffix.lower(), "text") if args.output else "text"
    )
    try:
        report = audit_backtest(
            **_inputs(args, parser),
            cost_bps=args.cost_bps,
            periods_per_year=args.periods_per_year,
            haircut_method=args.haircut_method,
            n_jobs=args.jobs,
            standard_error=args.standard_error,
            hac_bandwidth=args.hac_bandwidth,
            interval=args.interval,
            seed=args.seed,
            trial_correlation=args.trial_correlation,
            trial_max_lag=args.trial_max_lag,
        )
    except (InputError, ValueError) as e:
        print(f"backtest-audit: error: {e}", file=sys.stderr)
        return 2

    text = _render(report, fmt, args.title)
    if args.output:
        try:
            Path(args.output).write_text(text, encoding="utf-8")
        except OSError as e:
            print(f"backtest-audit: error: cannot write {args.output}: {e}", file=sys.stderr)
            return 2
        print(f"{args.output}: {report.grade.upper()}", file=sys.stderr)
    else:
        sys.stdout.write(text)

    if args.fail_on != "never" and _SEVERITY[report.grade] >= _SEVERITY[args.fail_on]:
        return 1
    return 0
