"""Power of single-step and step-down max-T on families with several real edges.

Each family has N = 100 configurations of T daily returns in independent groups;
configurations in one group share a factor with correlation ``rho``, and every
configuration of group ``g`` has the annual Sharpe ratio ``sharpes[g]`` (zero
for the groups not listed). For each adjustment the script prints

* FWER: share of paths on which any configuration *without* an edge has an
  adjusted p-value below 0.05 (a method that controls the family-wise error
  rate stays at or below 5% whatever the edges),
* power: average share of the configurations *with* an edge that are rejected,
  overall and for the weakest edge group alone.

The two-sided t-statistics are ``SR * sqrt(T)``, as in
:func:`backtest_audit.haircut_sharpe_ratios` with the default standard error.
Used for docs/design.md, section 4, "Step-down max-T".

    python benchmarks/maxt_stepdown.py
    python benchmarks/maxt_stepdown.py --paths 1000 --obs 252
"""

from __future__ import annotations

import argparse
import sys
import time
from typing import NamedTuple

import numpy as np

from backtest_audit import adjust_pvalues, maxt_adjusted_pvalues, sharpe_pvalues


class Family(NamedTuple):
    name: str
    n_groups: int
    rho: float
    sharpes: tuple[float, ...]  # annual, per group, from group 0


FAMILIES = (
    Family("10 of 100 independent, SR 1.5", 10, 0.0, (1.5,)),
    Family("5 groups of 20, rho = 0.9, SR 2.0 / 1.0", 5, 0.9, (2.0, 1.0)),
    Family("2 groups of 50, rho = 0.9, SR 2.0 / 1.2", 2, 0.9, (2.0, 1.2)),
    Family("10 groups of 10, rho = 0.5, SR 2.0 / 1.5 / 1.0", 10, 0.5, (2.0, 1.5, 1.0)),
)
N = 100
METHODS = ("holm", "maxt", "maxt_stepdown")


def simulate(rng: np.random.Generator, fam: Family, t: int) -> tuple[np.ndarray, np.ndarray]:
    """Returns and the per-configuration annual Sharpe ratio that was injected."""
    if fam.rho == 0.0:
        x = rng.standard_normal((t, N))
    else:
        size = N // fam.n_groups
        common = np.repeat(rng.standard_normal((t, fam.n_groups)), size, axis=1)
        x = np.sqrt(fam.rho) * common + np.sqrt(1.0 - fam.rho) * rng.standard_normal((t, N))
    size = N // fam.n_groups
    edge = np.zeros(N)
    for g, sr in enumerate(fam.sharpes):
        edge[g * size : (g + 1) * size] = sr
    x += edge / np.sqrt(252.0)
    return 0.01 * x * np.linspace(0.5, 2.0, N), edge


def adjusted(m: np.ndarray, method: str, draws: int, seed: int) -> np.ndarray:
    t = m.shape[0]
    sr = m.mean(axis=0) / m.std(axis=0, ddof=1)
    if method.startswith("maxt"):
        corr = np.corrcoef(m, rowvar=False)
        step = method == "maxt_stepdown"
        return maxt_adjusted_pvalues(
            sr * np.sqrt(t), corr, step_down=step, n_draws=draws, seed=seed
        )
    return adjust_pvalues(sharpe_pvalues(sr, t), method)  # type: ignore[arg-type]


def run(fam: Family, paths: int, t: int, draws: int, seed: int) -> np.ndarray:
    """``(len(METHODS), 3)``: FWER, power, power on the weakest edge group.

    The FWER is NaN when every configuration has an edge.
    """
    rng = np.random.default_rng(seed)
    out = np.zeros((len(METHODS), 3))
    for i in range(paths):
        m, edge = simulate(rng, fam, t)
        weakest = edge == min(fam.sharpes)
        for k, method in enumerate(METHODS):
            reject = adjusted(m, method, draws, seed=i) < 0.05
            out[k] += (np.any(reject[edge == 0]), reject[edge > 0].mean(), reject[weakest].mean())
    if len(fam.sharpes) == fam.n_groups:
        out[:, 0] = np.nan
    return out / paths


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--paths", type=int, default=300)
    p.add_argument("--obs", type=int, default=1_000)
    p.add_argument("--draws", type=int, default=10_000)
    p.add_argument("--seed", type=int, default=7)
    args = p.parse_args()

    print(f"T = {args.obs}, {args.paths} paths, adjusted p < 0.05\n")
    print("| family | method | FWER | power | power, weakest group |")
    print("|---|---|---:|---:|---:|")
    for fam in FAMILIES:
        start = time.perf_counter()
        rates = run(fam, args.paths, args.obs, args.draws, args.seed)
        for method, (fwer, power, weakest) in zip(METHODS, rates, strict=True):
            cell = "-" if np.isnan(fwer) else f"{fwer:.1%}"
            print(f"| {fam.name} | {method} | {cell} | {power:.1%} | {weakest:.1%} |")
        print(f"{fam.name}: {time.perf_counter() - start:.0f} s", file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
