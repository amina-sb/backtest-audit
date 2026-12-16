"""Time probability_of_backtest_overfitting over a grid of S (splits) and N (trials).

Prints a Markdown table of the best wall time over ``--repeat`` runs for each
backend, so the numbers can be pasted into docs/design.md together with the
machine they came from. Returns are synthetic noise: CSCV's cost does not
depend on the values.

    python benchmarks/bench_cscv.py --splits 12 16 20 --trials 10 100 1000
    python benchmarks/bench_cscv.py --backends numpy cpp
    python benchmarks/bench_cscv.py --backends cpp --tie-tolerance 0
    python benchmarks/bench_cscv.py --backends cpp --jobs 2
"""

from __future__ import annotations

import argparse
import math
import platform
import time

import numpy as np

from backtest_audit import probability_of_backtest_overfitting
from backtest_audit.pbo import Backend


def best_time(
    returns: np.ndarray,
    n_splits: int,
    backend: Backend,
    repeat: int,
    tie_tolerance: float,
    n_jobs: int,
) -> float:
    times = []
    for _ in range(repeat):
        start = time.perf_counter()
        probability_of_backtest_overfitting(
            returns,
            n_splits=n_splits,
            backend=backend,
            tie_tolerance=tie_tolerance,
            n_jobs=n_jobs,
        )
        times.append(time.perf_counter() - start)
    return min(times)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--splits", type=int, nargs="+", default=[12, 16, 20])
    parser.add_argument("--trials", type=int, nargs="+", default=[10, 100, 1000])
    parser.add_argument("--obs", type=int, default=2520, help="rows T (default: 10 years daily)")
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--tie-tolerance", type=float, default=1e-9)
    parser.add_argument("--jobs", type=int, default=1, help="threads for the cpp backend")
    parser.add_argument(
        "--backends", nargs="+", choices=["numpy", "cpp"], default=["numpy"], metavar="BACKEND"
    )
    args = parser.parse_args()
    backends: list[Backend] = args.backends

    rng = np.random.default_rng(args.seed)
    print(
        f"T = {args.obs}, best of {args.repeat}, tie tolerance {args.tie_tolerance:g}, "
        f"{args.jobs} job(s), numpy {np.__version__}, {platform.machine()}"
    )
    print()
    columns = [f"{b} s | {b} us/split" for b in backends]
    if len(backends) == 2:
        columns.append(f"{backends[0]} / {backends[1]}")
    print("| S | splits | N | " + " | ".join(columns) + " |")
    print("| ---: | ---: | ---: |" + " ---: |" * (2 * len(backends) + (len(backends) == 2)))
    for n_trials in args.trials:
        returns = rng.normal(0.0, 0.01, size=(args.obs, n_trials))
        for n_splits in args.splits:
            n_comb = math.comb(n_splits, n_splits // 2)
            seconds = [
                best_time(returns, n_splits, b, args.repeat, args.tie_tolerance, args.jobs)
                for b in backends
            ]
            cells = [f"{s:.3f} | {s / n_comb * 1e6:.2f}" for s in seconds]
            if len(seconds) == 2:
                cells.append(f"{seconds[0] / seconds[1]:.1f}x")
            print(f"| {n_splits} | {n_comb:,} | {n_trials:,} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
