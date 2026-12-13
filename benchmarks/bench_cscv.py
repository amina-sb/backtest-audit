"""Time probability_of_backtest_overfitting over a grid of S (splits) and N (trials).

Prints a Markdown table of the best wall time over ``--repeat`` runs, so the
numbers can be pasted into docs/design.md together with the machine they came
from. Returns are synthetic noise: CSCV's cost does not depend on the values.

    python benchmarks/bench_cscv.py --splits 12 16 20 --trials 10 100 1000
"""

from __future__ import annotations

import argparse
import math
import platform
import time

import numpy as np

from backtest_audit import probability_of_backtest_overfitting


def best_time(returns: np.ndarray, n_splits: int, repeat: int) -> float:
    times = []
    for _ in range(repeat):
        start = time.perf_counter()
        probability_of_backtest_overfitting(returns, n_splits=n_splits)
        times.append(time.perf_counter() - start)
    return min(times)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--splits", type=int, nargs="+", default=[12, 16, 20])
    parser.add_argument("--trials", type=int, nargs="+", default=[10, 100, 1000])
    parser.add_argument("--obs", type=int, default=2520, help="rows T (default: 10 years daily)")
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    print(f"T = {args.obs}, best of {args.repeat}, numpy {np.__version__}, {platform.machine()}")
    print()
    print("| S | splits | N | seconds | microseconds per split |")
    print("| ---: | ---: | ---: | ---: | ---: |")
    for n_trials in args.trials:
        returns = rng.normal(0.0, 0.01, size=(args.obs, n_trials))
        for n_splits in args.splits:
            n_comb = math.comb(n_splits, n_splits // 2)
            seconds = best_time(returns, n_splits, args.repeat)
            print(
                f"| {n_splits} | {n_comb:,} | {n_trials:,} | {seconds:.3f} "
                f"| {seconds / n_comb * 1e6:.1f} |"
            )


if __name__ == "__main__":
    main()
