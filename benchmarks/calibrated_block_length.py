"""Coverage of the studentized Sharpe interval: plug-in against calibrated block length.

For each return process and length, simulates series with a known per-period
Sharpe ratio, builds the 95% studentized interval once with the Politis-White
block length and once with calibrated_block_length, and prints a Markdown table
of coverage, median block length and median half-width relative to the
plug-in interval. Used for docs/design.md, section 2.

    python benchmarks/calibrated_block_length.py
    python benchmarks/calibrated_block_length.py --paths 300 --lengths 120 250 --jobs 2
    python benchmarks/calibrated_block_length.py --ar-order aic   # order chosen by AIC
    python benchmarks/calibrated_block_length.py --bias-correct   # bias-corrected AR(1)
"""

from __future__ import annotations

import argparse
import math
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from backtest_audit import calibrated_block_length, sharpe_confidence_interval

# Returns a zero-mean series and its stationary standard deviation.
Generator = Callable[[np.random.Generator, int], tuple[np.ndarray, float]]


def ar1(rho: float) -> Generator:
    def gen(rng: np.random.Generator, t: int) -> tuple[np.ndarray, float]:
        burn = 300
        e = rng.standard_normal(t + burn)
        x = np.empty_like(e)
        x[0] = e[0] / math.sqrt(1.0 - rho * rho)
        for i in range(1, e.size):
            x[i] = rho * x[i - 1] + e[i]
        return x[burn:], 1.0 / math.sqrt(1.0 - rho * rho)

    return gen


def moving_sum(window: int) -> Generator:
    def gen(rng: np.random.Generator, t: int) -> tuple[np.ndarray, float]:
        e = rng.standard_normal(t + window - 1)
        return np.convolve(e, np.ones(window), "valid"), math.sqrt(window)

    return gen


def garch(rng: np.random.Generator, t: int) -> tuple[np.ndarray, float]:
    # GARCH(1, 1) with omega = 0.05, alpha = 0.1, beta = 0.85: unit variance.
    burn = 500
    e = rng.standard_normal(t + burn)
    x = np.empty(t + burn)
    h = 1.0
    for i in range(t + burn):
        if i:
            h = 0.05 + 0.1 * x[i - 1] ** 2 + 0.85 * h
        x[i] = math.sqrt(h) * e[i]
    return x[burn:], 1.0


PROCESSES: dict[str, Generator] = {
    "i.i.d.": ar1(0.0),
    "AR(1), 0.5": ar1(0.5),
    "AR(1), 0.8": ar1(0.8),
    "MA 5": moving_sum(5),
    "MA 20": moving_sum(20),
    "GARCH(1, 1)": garch,
}


def one_path(
    task: tuple[str, int, float, int, int | str, bool, int],
) -> tuple[bool, bool, float, float, float]:
    name, t, sharpe, n_boot, ar_order, bias_correct, seed = task
    rng = np.random.default_rng(seed)
    noise, sd = PROCESSES[name](rng, t)
    x = sharpe * sd + noise
    plug = sharpe_confidence_interval(x, n_boot=n_boot, method="studentized", seed=rng)
    b = calibrated_block_length(
        x, ar_order=ar_order, bias_correct=bias_correct, seed=rng
    ).block_length
    cal = sharpe_confidence_interval(
        x, n_boot=n_boot, method="studentized", block_length=b, seed=rng
    )
    return (
        plug.lower <= sharpe <= plug.upper,
        cal.lower <= sharpe <= cal.upper,
        plug.block_length,
        float(b),
        (cal.upper - cal.lower) / (plug.upper - plug.lower),
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    p.add_argument("--paths", type=int, default=300)
    p.add_argument("--lengths", type=int, nargs="+", default=[250])
    p.add_argument("--processes", nargs="+", default=list(PROCESSES))
    p.add_argument("--sharpe", type=float, default=0.1, help="per-period Sharpe ratio")
    p.add_argument("--n-boot", type=int, default=299)
    p.add_argument(
        "--ar-order", default="1", help="order of the calibration's pseudo world, or 'aic'"
    )
    p.add_argument(
        "--bias-correct", action="store_true", help="correct the AR(1) for its small-sample bias"
    )
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--seed", type=int, default=11)
    args = p.parse_args()
    ar_order = args.ar_order if args.ar_order == "aic" else int(args.ar_order)

    print("| Returns | T | plug-in | calibrated | block, plug-in | block, calibrated | width |")
    print("| --- | --- | --- | --- | --- | --- | --- |")
    with ProcessPoolExecutor(args.jobs) as pool:
        for t in args.lengths:
            for k, name in enumerate(args.processes):
                seeds = np.random.SeedSequence([args.seed, t, k]).generate_state(args.paths)
                tasks = [
                    (name, t, args.sharpe, args.n_boot, ar_order, args.bias_correct, int(s))
                    for s in seeds
                ]
                rows = np.array(list(pool.map(one_path, tasks, chunksize=4)), dtype=float)
                print(
                    f"| {name} | {t:,} | {rows[:, 0].mean():.1%} | {rows[:, 1].mean():.1%} "
                    f"| {np.median(rows[:, 2]):.0f} | {np.median(rows[:, 3]):.0f} "
                    f"| {np.median(rows[:, 4]):.2f} |",
                    flush=True,
                )


if __name__ == "__main__":
    main()
