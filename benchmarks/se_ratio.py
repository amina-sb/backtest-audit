"""Distribution of the HAC / i.i.d. Sharpe standard-error ratio by return process.

This is the ratio graded by the serial-dependence check of audit_overfitting.
Prints a Markdown table (median, 99th percentile and the share of paths above
the warn threshold) for i.i.d. processes, which should not warn, and for
autocorrelated ones, which should. Used for docs/design.md, section 5.

    python benchmarks/se_ratio.py
    python benchmarks/se_ratio.py --paths 1000 --lengths 252 1000 2500
"""

from __future__ import annotations

import argparse
from collections.abc import Callable

import numpy as np

from backtest_audit import return_moments, sharpe_hac_standard_error, sharpe_standard_error

Generator = Callable[[np.random.Generator, int], np.ndarray]


def ar1(rho: float) -> Generator:
    def gen(rng: np.random.Generator, t: int) -> np.ndarray:
        burn = 200
        e = rng.standard_normal(t + burn)
        x = np.empty_like(e)
        x[0] = e[0]
        for i in range(1, e.size):
            x[i] = rho * x[i - 1] + e[i]
        return x[burn:]

    return gen


def garch(rng: np.random.Generator, t: int) -> np.ndarray:
    # GARCH(1, 1) with omega = 0.05, alpha = 0.1, beta = 0.85: unit variance.
    e = rng.standard_normal(t)
    x = np.empty(t)
    h = 1.0
    for i in range(t):
        if i:
            h = 0.05 + 0.1 * x[i - 1] ** 2 + 0.85 * h
        x[i] = np.sqrt(h) * e[i]
    return x


def overlapping(window: int) -> Generator:
    def gen(rng: np.random.Generator, t: int) -> np.ndarray:
        e = rng.standard_normal(t + window - 1)
        return np.convolve(e, np.ones(window), "valid")

    return gen


PROCESSES: dict[str, Generator] = {
    "i.i.d. normal": lambda rng, t: rng.standard_normal(t),
    "i.i.d. t(4)": lambda rng, t: rng.standard_t(4, t) / np.sqrt(2.0),
    "GARCH(1, 1)": garch,
    "AR(1), rho = -0.2": ar1(-0.2),
    "AR(1), rho = 0.1": ar1(0.1),
    "AR(1), rho = 0.2": ar1(0.2),
    "AR(1), rho = 0.3": ar1(0.3),
    "5-period overlapping": overlapping(5),
}


def se_ratio(x: np.ndarray) -> float:
    m = return_moments(x)
    iid = sharpe_standard_error(m.sharpe, m.n_obs, skew=m.skew, kurtosis=m.kurtosis)
    return sharpe_hac_standard_error(x) / iid


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    p.add_argument("--paths", type=int, default=400)
    p.add_argument("--lengths", type=int, nargs="+", default=[252, 1000])
    p.add_argument("--sharpe", type=float, default=0.05, help="per-period Sharpe ratio")
    p.add_argument("--threshold", type=float, default=1.2)
    p.add_argument("--seed", type=int, default=7)
    args = p.parse_args()

    rng = np.random.default_rng(args.seed)
    print(f"| process | T | median | p99 | share > {args.threshold} |")
    print("|---|---:|---:|---:|---:|")
    for name, gen in PROCESSES.items():
        for t in args.lengths:
            r = np.empty(args.paths)
            for i in range(args.paths):
                x = gen(rng, t)
                r[i] = se_ratio(args.sharpe * x.std() + x)
            print(
                f"| {name} | {t} | {np.median(r):.2f} | {np.quantile(r, 0.99):.2f} "
                f"| {np.mean(r > args.threshold):.1%} |"
            )


if __name__ == "__main__":
    main()
