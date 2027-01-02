"""How much the calibrated block length depends on the calibration's own seed.

For each return process, simulates a few series and calibrates each one with
several seeds. Prints a Markdown table with the median chosen block length and
the spread of log2(block length) across seeds, once for the current rule (the
candidate whose coverage is closest to 95%) and once after an isotonic
(non-decreasing) fit of the coverage curve; the share of the seed-to-seed
variance of the coverage curve that shifts every candidate alike; and the
spread of the interval width across seeds with the current rule. Used for
docs/design.md, section 2.

    python benchmarks/calibration_stability.py
    python benchmarks/calibration_stability.py --lengths 120 250 --series 10 --seeds 10 --jobs 2
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from calibrated_block_length import PROCESSES

from backtest_audit import calibrated_block_length, sharpe_confidence_interval


def isotonic(y: np.ndarray) -> np.ndarray:
    """Least-squares non-decreasing fit of equally weighted points (pool adjacent violators)."""
    means: list[float] = []
    sizes: list[int] = []
    for v in y:
        means.append(float(v))
        sizes.append(1)
        while len(means) > 1 and means[-2] > means[-1]:
            n = sizes[-2] + sizes[-1]
            means[-2:] = [(means[-2] * sizes[-2] + means[-1] * sizes[-1]) / n]
            sizes[-2:] = [n]
    return np.repeat(means, sizes)


def one_series(task: tuple[str, int, float, int, int]) -> np.ndarray:
    """Per seed: block length closest to 95% raw and after the fit, width, coverage curve."""
    name, t, sharpe, n_seeds, seed = task
    rng = np.random.default_rng(seed)
    noise, sd = PROCESSES[name](rng, t)
    x = sharpe * sd + noise
    rows = []
    for k in range(n_seeds):
        cal = calibrated_block_length(x, seed=np.random.default_rng([seed, k]))
        lengths = np.array(cal.block_lengths)
        coverage = np.array(cal.coverage)
        smooth = lengths[np.argmin(np.abs(isotonic(coverage) - cal.confidence))]
        # Same resamples for every seed, so the width changes only with the block length.
        ci = sharpe_confidence_interval(
            x, n_boot=999, method="studentized", block_length=cal.block_length, seed=0
        )
        rows.append([cal.block_length, smooth, ci.upper - ci.lower, *coverage])
    return np.array(rows)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    p.add_argument("--lengths", type=int, nargs="+", default=[120])
    p.add_argument("--processes", nargs="+", default=list(PROCESSES))
    p.add_argument("--series", type=int, default=10, help="series per process")
    p.add_argument("--seeds", type=int, default=10, help="calibration seeds per series")
    p.add_argument("--sharpe", type=float, default=0.1, help="per-period Sharpe ratio")
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--seed", type=int, default=5)
    args = p.parse_args()

    print(
        "| Returns | T | block, closest | block, isotonic | sd log2(b), closest "
        "| sd log2(b), isotonic | choice changed | common shift | width CV |"
    )
    print("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    with ProcessPoolExecutor(args.jobs) as pool:
        for t in args.lengths:
            for k, name in enumerate(args.processes):
                seeds = np.random.SeedSequence([args.seed, t, k]).generate_state(args.series)
                tasks = [(name, t, args.sharpe, args.seeds, int(s)) for s in seeds]
                res = np.stack(list(pool.map(one_series, tasks)))  # series, seed, column
                closest, smooth, width, curves = res[..., 0], res[..., 1], res[..., 2], res[..., 3:]
                level = curves.mean(axis=2, keepdims=True)
                common = level.var(axis=1).mean()
                own = (curves - level).var(axis=1).mean(axis=1).mean()
                cv = (width.std(axis=1) / width.mean(axis=1)).mean()
                print(
                    f"| {name} | {t:,} | {np.median(closest):.0f} | {np.median(smooth):.0f} "
                    f"| {np.log2(closest).std(axis=1).mean():.2f} "
                    f"| {np.log2(smooth).std(axis=1).mean():.2f} "
                    f"| {np.mean(closest != smooth):.0%} | {common / (common + own):.0%} "
                    f"| {cv:.1%} |",
                    flush=True,
                )


if __name__ == "__main__":
    main()
