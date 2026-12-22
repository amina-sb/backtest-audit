"""Per-bar against long-run correlation for correlated-trial adjustments.

Every configuration has a true Sharpe ratio of zero. For each family the script
prints the median effective number of trials (``effective_number_of_trials``)
and the family-wise error of the Gaussian max-T on HAC-studentized statistics
(share of paths on which any adjusted p-value is below 0.05) with three
correlations: of the per-bar returns, ``long_run_correlation``, and
``long_run_correlation(..., max_lag=L)`` with the family's ``L``.

Families:

* independent: white noise, at several lengths, where the long-run estimate
  only adds sampling noise and the lag search can only find chance relations;
* lead-lag: 10 independent signals, each traded at 5 delays (lagged copies,
  uncorrelated bar by bar), about 10 tests; once at delays 0-4 and once at
  0, 5, ..., 20;
* holding periods: 10 independent signals, each held for 1 to 5 bars
  (overlapping sums of the same bar returns), about 10 tests;
* overlapping: 20 configurations with 5-bar overlapping returns, with
  correlation 0.5, where all correlations agree, and independent, where the
  autocorrelation makes chance cross-correlations larger.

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
    maxt_adjusted_pvalues,
    sharpe_hac_standard_error,
)
from backtest_audit.trials import TrialCorrelation, null_correlation


def independent(n: int) -> Callable[[np.random.Generator, int], np.ndarray]:
    return lambda rng, t: rng.standard_normal((t, n))


def lead_lag(delays: tuple[int, ...]) -> Callable[[np.random.Generator, int], np.ndarray]:
    top = max(delays)

    def simulate(rng: np.random.Generator, t: int) -> np.ndarray:
        e = rng.standard_normal((t + top, 10))
        return np.hstack([e[top - lag : t + top - lag] for lag in delays])

    return simulate


def holding_periods(rng: np.random.Generator, t: int) -> np.ndarray:
    c = np.vstack([np.zeros((1, 10)), np.cumsum(rng.standard_normal((t + 4, 10)), axis=0)])
    return np.hstack([c[4 + 1 :] - c[4 + 1 - h : c.shape[0] - h] for h in range(1, 6)])


def overlapping(rho: float) -> Callable[[np.random.Generator, int], np.ndarray]:
    def simulate(rng: np.random.Generator, t: int) -> np.ndarray:
        e = np.sqrt(rho) * rng.standard_normal((t + 4, 1)) + np.sqrt(
            1.0 - rho
        ) * rng.standard_normal((t + 4, 20))
        c = np.vstack([np.zeros((1, 20)), np.cumsum(e, axis=0)])
        return c[5:] - c[:-5]

    return simulate


Simulate = Callable[[np.random.Generator, int], np.ndarray]
# name, T, simulator, max_lag for the aligned estimate
FAMILIES: tuple[tuple[str, int, Simulate, int], ...] = (
    ("50 independent", 250, independent(50), 5),
    ("50 independent", 1_000, independent(50), 5),
    ("50 independent", 1_000, independent(50), 20),
    ("50 independent", 2_500, independent(50), 5),
    ("lead-lag, 10 signals x delays 0-4", 1_000, lead_lag((0, 1, 2, 3, 4)), 5),
    ("lead-lag, 10 signals x delays 0-20 by 5", 1_000, lead_lag((0, 5, 10, 15, 20)), 20),
    ("holding periods 1-5, 10 signals", 1_000, holding_periods, 5),
    ("overlapping 5-bar, 20 at rho = 0.5", 1_000, overlapping(0.5), 5),
    ("overlapping 5-bar, 20 independent", 1_000, overlapping(0.0), 5),
)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--paths", type=int, default=300)
    p.add_argument("--draws", type=int, default=2_000)
    p.add_argument("--seed", type=int, default=17)
    args = p.parse_args()

    print(f"{args.paths} paths, max-T on HAC t-statistics, FWER at 5%\n")
    print(
        "| family | T | L | eff. N, per-bar | long-run | aligned "
        "| FWER, per-bar | long-run | aligned |"
    )
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for name, t, simulate, max_lag in FAMILIES:
        start = time.perf_counter()
        rng = np.random.default_rng(args.seed)
        n_eff = np.empty((args.paths, 3))
        hits = np.zeros(3)
        for i in range(args.paths):
            m = simulate(rng, t)
            stat = m.mean(axis=0) / m.std(axis=0, ddof=1)
            stat /= np.array([sharpe_hac_standard_error(c) for c in m.T])
            settings: tuple[tuple[TrialCorrelation, int], ...] = (
                ("returns", 0),
                ("long_run", 0),
                ("long_run", max_lag),
            )
            for k, (kind, lag) in enumerate(settings):
                eff = effective_number_of_trials(
                    m, n_draws=args.draws, seed=i, correlation=kind, max_lag=lag
                )
                n_eff[i, k] = eff.n_effective
                corr = null_correlation(m, kind, lag)
                hits[k] += bool(np.any(maxt_adjusted_pvalues(stat, corr, seed=i) < 0.05))
        med = np.median(n_eff, axis=0)
        rate = hits / args.paths
        print(
            f"| {name} | {t:,} | {max_lag} | {med[0]:.1f} | {med[1]:.1f} | {med[2]:.1f} "
            f"| {rate[0]:.1%} | {rate[1]:.1%} | {rate[2]:.1%} |",
            flush=True,
        )
        print(f"{name}, T = {t}: {time.perf_counter() - start:.0f} s", file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
