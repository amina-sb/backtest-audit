"""Family-wise error and power of the Sharpe-ratio haircuts for correlated trials.

Each family has N = 100 configurations of T daily returns in independent groups;
configurations in one group share a factor with correlation ``rho``. Under the
null no configuration has skill; in the power rows every configuration of
group 0 has an annual Sharpe ratio of ``group_sharpe``. For each family the
script prints a Markdown table with, per adjustment, the share of paths on
which

* null rows: *any* configuration has an adjusted p-value below 0.05 (the
  family-wise error rate; a method that controls it stays at or below 5%),
* power rows: the best configuration has an adjusted p-value below 0.05.

The two-sided t-statistics are ``SR * sqrt(T)``, as in
:func:`backtest_audit.haircut_sharpe_ratios` with the default standard error.
Used for docs/design.md, section 4, "Correlated tests: max-T".

    python benchmarks/maxt_fwer.py
    python benchmarks/maxt_fwer.py --paths 1000 --obs 252
"""

from __future__ import annotations

import argparse
from typing import NamedTuple

import numpy as np

from backtest_audit import adjust_pvalues, maxt_adjusted_pvalues, sharpe_pvalues


class Family(NamedTuple):
    name: str
    n_groups: int
    rho: float
    group_sharpe: float = 0.0  # annual, every configuration of group 0


FAMILIES = (
    Family("100 independent", 100, 0.0),
    Family("1 group, rho = 0.5", 1, 0.5),
    Family("1 group, rho = 0.9", 1, 0.9),
    Family("5 groups of 20, rho = 0.9", 5, 0.9),
    Family("4 groups of 25 copies", 4, 1.0),
    Family("1 of 100 independent, SR 1.5", 100, 0.0, 1.5),
    Family("5 groups of 20, rho = 0.9, SR 1.5", 5, 0.9, 1.5),
    Family("1 group, rho = 0.9, SR 1.5", 1, 0.9, 1.5),
)
N = 100
METHODS = ("bonferroni", "holm", "bhy", "maxt")


def simulate(rng: np.random.Generator, fam: Family, t: int) -> np.ndarray:
    size = N // fam.n_groups
    common = np.repeat(rng.standard_normal((t, fam.n_groups)), size, axis=1)
    own = rng.standard_normal((t, N))
    x = np.sqrt(fam.rho) * common + np.sqrt(1.0 - fam.rho) * own
    x[:, :size] += fam.group_sharpe / np.sqrt(252.0)
    return 0.01 * x * np.linspace(0.5, 2.0, N)


def adjusted(m: np.ndarray, method: str, draws: int, seed: int) -> np.ndarray:
    t = m.shape[0]
    sr = m.mean(axis=0) / m.std(axis=0, ddof=1)
    if method == "maxt":
        corr = np.corrcoef(m, rowvar=False)
        return maxt_adjusted_pvalues(sr * np.sqrt(t), corr, n_draws=draws, seed=seed)
    return adjust_pvalues(sharpe_pvalues(sr, t), method)  # type: ignore[arg-type]


def run(fam: Family, paths: int, t: int, draws: int, seed: int) -> list[float]:
    rng = np.random.default_rng(seed)
    rejected = np.zeros(len(METHODS))
    for i in range(paths):
        m = simulate(rng, fam, t)
        best = int(np.argmax(m.mean(axis=0) / m.std(axis=0, ddof=1)))
        for k, method in enumerate(METHODS):
            q = adjusted(m, method, draws, seed=i)
            hit = q[best] < 0.05 if fam.group_sharpe else np.any(q < 0.05)
            rejected[k] += hit
    return list(rejected / paths)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--paths", type=int, default=400)
    p.add_argument("--obs", type=int, default=1_000)
    p.add_argument("--draws", type=int, default=10_000)
    p.add_argument("--seed", type=int, default=7)
    args = p.parse_args()

    print(f"T = {args.obs}, {args.paths} paths, adjusted p < 0.05\n")
    print("| family | " + " | ".join(METHODS) + " |")
    print("|---|" + "---:|" * len(METHODS))
    for fam in FAMILIES:
        rates = run(fam, args.paths, args.obs, args.draws, args.seed)
        cells = " | ".join(f"{r:.1%}" for r in rates)
        print(f"| {fam.name} | {cells} |", flush=True)


if __name__ == "__main__":
    main()
