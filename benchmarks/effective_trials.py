"""Rejection rates of the DSR with four ways of counting correlated trials.

Each family has N = 100 configurations of T daily returns in independent groups;
configurations in one group share a factor with correlation ``rho``. Under the
null no configuration has skill; in the power rows every configuration of
group 0 has an annual Sharpe ratio of ``group_sharpe``. For each family the
script prints a Markdown table: the median effective number of trials and the
share of paths on which the best configuration's DSR is at least 0.95 when the
benchmark is

* ``N``: N trials with the cross-sectional variance of their Sharpe ratios
  (Bailey & Lopez de Prado 2014, the default),
* ``groups``: the true number of groups with the same variance (what the
  ``n_trials`` docstring used to suggest),
* ``groups, agg.``: the true number of groups with the variance of the groups'
  equal-weighted Sharpe ratios, as in Lopez de Prado (2019) with a perfect
  clustering,
* ``effective``: the simulated expected maximum of the correlated trials
  (:func:`backtest_audit.effective_number_of_trials`).

Used for docs/design.md, section 2, "Correlated trials".

    python benchmarks/effective_trials.py
    python benchmarks/effective_trials.py --paths 1000 --obs 252
"""

from __future__ import annotations

import argparse
from typing import NamedTuple

import numpy as np

from backtest_audit import (
    deflated_sharpe_ratio,
    deflated_sharpe_ratio_from_trials,
    effective_number_of_trials,
)
from backtest_audit.stats import return_moments


class Family(NamedTuple):
    name: str
    n_groups: int
    rho: float
    group_sharpe: float = 0.0  # annual, every configuration of group 0


FAMILIES = (
    Family("100 independent", 100, 0.0),
    Family("1 group, rho = 0.5", 1, 0.5),
    Family("2 groups of 50, rho = 0.9", 2, 0.9),
    Family("5 groups of 20, rho = 0.9", 5, 0.9),
    Family("10 groups of 10, rho = 0.5", 10, 0.5),
    Family("4 groups of 25 copies", 4, 1.0),
    Family("5 groups of 20, rho = 0.9, SR 1.5", 5, 0.9, 1.5),
    Family("4 groups of 25 copies, SR 1.5", 4, 1.0, 1.5),
)
N = 100
METHODS = ("N", "groups", "groups, agg.", "effective")


def simulate(rng: np.random.Generator, fam: Family, t: int) -> np.ndarray:
    size = N // fam.n_groups
    common = np.repeat(rng.standard_normal((t, fam.n_groups)), size, axis=1)
    own = rng.standard_normal((t, N))
    x = np.sqrt(fam.rho) * common + np.sqrt(1.0 - fam.rho) * own
    x[:, :size] += fam.group_sharpe / np.sqrt(252.0)
    # Copies at different leverage: the same Sharpe ratio, different volatility.
    return 0.01 * x * np.linspace(0.5, 2.0, N)


def group_dsr(m: np.ndarray, n_groups: int, aggregate: bool) -> float:
    srs = m.mean(axis=0) / m.std(axis=0, ddof=1)
    best = return_moments(m[:, int(np.argmax(srs))])
    if n_groups == 1:
        n_trials, variance = 1, 0.0
    elif aggregate:
        groups = np.split(m / m.std(axis=0, ddof=1), n_groups, axis=1)
        agg = np.column_stack([g.mean(axis=1) for g in groups])
        n_trials, variance = n_groups, float(np.var(agg.mean(0) / agg.std(0, ddof=1), ddof=1))
    else:
        n_trials, variance = n_groups, float(np.var(srs, ddof=1))
    return deflated_sharpe_ratio(
        best.sharpe,
        best.n_obs,
        n_trials=n_trials,
        sharpe_variance=variance,
        skew=best.skew,
        kurtosis=best.kurtosis,
    ).dsr


def run(fam: Family, paths: int, t: int, draws: int, seed: int) -> tuple[float, list[float]]:
    rng = np.random.default_rng(seed)
    n_eff = np.empty(paths)
    passed = np.zeros(len(METHODS))
    for i in range(paths):
        m = simulate(rng, fam, t)
        eff = effective_number_of_trials(m, n_draws=draws, seed=i)
        n_eff[i] = eff.n_effective
        dsr = (
            deflated_sharpe_ratio_from_trials(m).dsr,
            group_dsr(m, fam.n_groups, aggregate=False),
            group_dsr(m, fam.n_groups, aggregate=True),
            deflated_sharpe_ratio_from_trials(m, n_trials=eff).dsr,
        )
        passed += np.array(dsr) >= 0.95
    return float(np.median(n_eff)), list(passed / paths)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--paths", type=int, default=400)
    p.add_argument("--obs", type=int, default=1_000)
    p.add_argument("--draws", type=int, default=2_000)
    p.add_argument("--seed", type=int, default=7)
    args = p.parse_args()

    print(f"T = {args.obs}, {args.paths} paths, DSR >= 0.95\n")
    print("| family | effective N | " + " | ".join(METHODS) + " |")
    print("|---|---:|" + "---:|" * len(METHODS))
    for fam in FAMILIES:
        n_eff, rates = run(fam, args.paths, args.obs, args.draws, args.seed)
        cells = " | ".join(f"{r:.1%}" for r in rates)
        print(f"| {fam.name} | {n_eff:.1f} | {cells} |", flush=True)


if __name__ == "__main__":
    main()
