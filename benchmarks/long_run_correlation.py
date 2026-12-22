"""Per-bar against long-run correlation for correlated-trial adjustments.

Every configuration has a true Sharpe ratio of zero. For each family the script
prints the median effective number of trials (``effective_number_of_trials``)
and the family-wise error of the Gaussian max-T on HAC-studentized statistics
(share of paths on which any adjusted p-value is below 0.05), once with the
correlation of the per-bar returns and once with ``long_run_correlation``.

Families:

* independent: white noise, at several lengths, where the long-run estimate
  only adds sampling noise;
* lead-lag: 10 independent signals, each traded at 5 delays (lagged copies,
  uncorrelated bar by bar), about 10 tests;
* holding periods: 10 independent signals, each held for 1 to 5 bars
  (overlapping sums of the same bar returns), about 10 tests;
* overlapping: 20 configurations with 5-bar overlapping returns and correlation
  0.5, where both correlations agree.

Used for docs/design.md, section 2, "Long-run correlation".

    python benchmarks/long_run_correlation.py
    python benchmarks/long_run_correlation.py --paths 1000
"""

from __future__ import annotations

import argparse
import sys
import time
from collections.abc import Callable

import numpy as np

from backtest_audit import (
    effective_number_of_trials,
    long_run_correlation,
    maxt_adjusted_pvalues,
    sharpe_hac_standard_error,
)
from backtest_audit.trials import TrialCorrelation


def independent(n: int) -> Callable[[np.random.Generator, int], np.ndarray]:
    return lambda rng, t: rng.standard_normal((t, n))


def lead_lag(rng: np.random.Generator, t: int) -> np.ndarray:
    e = rng.standard_normal((t + 4, 10))
    return np.hstack([e[4 - lag : t + 4 - lag] for lag in range(5)])


def holding_periods(rng: np.random.Generator, t: int) -> np.ndarray:
    c = np.vstack([np.zeros((1, 10)), np.cumsum(rng.standard_normal((t + 4, 10)), axis=0)])
    return np.hstack([c[4 + 1 :] - c[4 + 1 - h : c.shape[0] - h] for h in range(1, 6)])


def overlapping(rng: np.random.Generator, t: int) -> np.ndarray:
    e = np.sqrt(0.5) * rng.standard_normal((t + 4, 1)) + np.sqrt(0.5) * rng.standard_normal(
        (t + 4, 20)
    )
    c = np.vstack([np.zeros((1, 20)), np.cumsum(e, axis=0)])
    return c[5:] - c[:-5]


FAMILIES: tuple[tuple[str, int, Callable[[np.random.Generator, int], np.ndarray]], ...] = (
    ("50 independent", 250, independent(50)),
    ("50 independent", 1_000, independent(50)),
    ("50 independent", 2_500, independent(50)),
    ("lead-lag, 10 signals x 5 delays", 1_000, lead_lag),
    ("holding periods 1-5, 10 signals", 1_000, holding_periods),
    ("overlapping 5-bar, 20 at rho = 0.5", 1_000, overlapping),
)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--paths", type=int, default=300)
    p.add_argument("--draws", type=int, default=2_000)
    p.add_argument("--seed", type=int, default=17)
    args = p.parse_args()

    print(f"{args.paths} paths, max-T on HAC t-statistics, FWER at 5%\n")
    print("| family | T | eff. N, per-bar | eff. N, long-run | FWER, per-bar | FWER, long-run |")
    print("|---|---:|---:|---:|---:|---:|")
    for name, t, simulate in FAMILIES:
        start = time.perf_counter()
        rng = np.random.default_rng(args.seed)
        n_eff = np.empty((args.paths, 2))
        hits = np.zeros(2)
        for i in range(args.paths):
            m = simulate(rng, t)
            stat = m.mean(axis=0) / m.std(axis=0, ddof=1)
            stat /= np.array([sharpe_hac_standard_error(c) for c in m.T])
            corrs = (np.corrcoef(m, rowvar=False), long_run_correlation(m))
            kinds: tuple[TrialCorrelation, ...] = ("returns", "long_run")
            for k, kind in enumerate(kinds):
                eff = effective_number_of_trials(m, n_draws=args.draws, seed=i, correlation=kind)
                n_eff[i, k] = eff.n_effective
                hits[k] += bool(np.any(maxt_adjusted_pvalues(stat, corrs[k], seed=i) < 0.05))
        med = np.median(n_eff, axis=0)
        rate = hits / args.paths
        print(
            f"| {name} | {t:,} | {med[0]:.1f} | {med[1]:.1f} | {rate[0]:.1%} | {rate[1]:.1%} |",
            flush=True,
        )
        print(f"{name}, T = {t}: {time.perf_counter() - start:.0f} s", file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
