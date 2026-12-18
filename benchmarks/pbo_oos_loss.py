"""PBO and the OOS loss probability of the IS winner, by family of configurations.

Each family has N configurations of T daily returns with a common factor
(correlation ``rho`` between configurations) and an annual Sharpe ratio that is
either shared by all configurations, held by one of them, or zero. For each
family the script runs audit_overfitting on many paths and prints a Markdown
table: the median PBO, the share of paths where PBO alone would fail the check,
the median OOS loss probability, and how often the PBO check and the whole
audit fail with and without the shared-edge exception
(``Thresholds.pbo_shared_edge_loss``). Used for docs/design.md, section 3.

    python benchmarks/pbo_oos_loss.py
    python benchmarks/pbo_oos_loss.py --paths 1000 --limit 0.1
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from typing import NamedTuple

import numpy as np

from backtest_audit import audit_overfitting
from backtest_audit.overfitting import Check, Thresholds


class Family(NamedTuple):
    name: str
    rho: float
    shared_sharpe: float  # annual, every configuration
    one_sharpe: float  # annual, added to configuration 0 only


FAMILIES = (
    Family("independent, no edge", 0.0, 0.0, 0.0),
    Family("rho = 0.8, no edge", 0.8, 0.0, 0.0),
    Family("rho = 0.95, no edge", 0.95, 0.0, 0.0),
    Family("independent, one edge (SR 1.5)", 0.0, 0.0, 1.5),
    Family("rho = 0.8, shared SR 0.7", 0.8, 0.7, 0.0),
    Family("rho = 0.8, shared SR 1.5", 0.8, 1.5, 0.0),
    Family("rho = 0.95, shared SR 1.0", 0.95, 1.0, 0.0),
    Family("rho = 0.95, shared SR 1.5", 0.95, 1.5, 0.0),
)


def simulate(rng: np.random.Generator, fam: Family, t: int, n: int) -> np.ndarray:
    common = rng.standard_normal((t, 1))
    own = rng.standard_normal((t, n))
    x = np.sqrt(fam.rho) * common + np.sqrt(1.0 - fam.rho) * own
    x += fam.shared_sharpe / np.sqrt(252.0)
    x[:, 0] += fam.one_sharpe / np.sqrt(252.0)
    return 0.01 * x


def pbo_grade(checks: list[Check]) -> str:
    (check,) = [c for c in checks if c.name == "probability_of_backtest_overfitting"]
    return check.grade


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    p.add_argument("--paths", type=int, default=400)
    p.add_argument("--obs", type=int, default=1_008)
    p.add_argument("--configs", type=int, default=24)
    p.add_argument("--limit", type=float, default=0.05, help="pbo_shared_edge_loss")
    p.add_argument("--seed", type=int, default=11)
    args = p.parse_args()

    rng = np.random.default_rng(args.seed)
    with_rule = Thresholds(pbo_shared_edge_loss=args.limit)
    without = Thresholds(pbo_shared_edge_loss=None)

    print(
        f"T = {args.obs}, N = {args.configs}, {args.paths} paths per family, "
        f"pbo_shared_edge_loss = {args.limit}\n"
    )
    print(
        "| family | median PBO | PBO >= 0.5 | median OOS loss | PBO check fails "
        "(PBO only / with exception) | audit fails (PBO only / with exception) |"
    )
    print("|---|---:|---:|---:|---:|---:|")
    for fam in FAMILIES:
        pbo, loss = [], []
        check_fail = np.zeros((args.paths, 2), dtype=bool)
        audit_fail = np.zeros((args.paths, 2), dtype=bool)
        for i in range(args.paths):
            audit = audit_overfitting(simulate(rng, fam, args.obs, args.configs))
            assert audit.pbo is not None
            pbo.append(audit.pbo.pbo)
            loss.append(audit.pbo.prob_oos_loss)
            for j, th in enumerate((without, with_rule)):
                graded = replace(audit, thresholds=th)
                check_fail[i, j] = pbo_grade(graded.checks()) == "fail"
                audit_fail[i, j] = graded.grade == "fail"
        cf, af = check_fail.mean(axis=0), audit_fail.mean(axis=0)
        print(
            f"| {fam.name} | {np.median(pbo):.2f} | {np.mean(np.array(pbo) >= 0.5):.0%} "
            f"| {np.median(loss):.1%} | {cf[0]:.0%} / {cf[1]:.0%} | {af[0]:.0%} / {af[1]:.0%} |"
        )


if __name__ == "__main__":
    main()
