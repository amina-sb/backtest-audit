"""Small-sample bias of the Yule-Walker AR(1) estimate, with and without the correction.

Simulates Gaussian AR(1) series, estimates the coefficient by the lag-one
sample autocorrelation around the sample mean (the calibration's pseudo world)
and prints T times the mean error, next to the first-order theory
-(1 + 4 phi) and after the correction phi_bc = (T r + 1) / (T - 4). Used for
docs/design.md, section 2.

    python benchmarks/ar1_bias.py
    python benchmarks/ar1_bias.py --lengths 120 --reps 50000
"""

from __future__ import annotations

import argparse

import numpy as np
from scipy import signal


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    p.add_argument("--lengths", type=int, nargs="+", default=[60, 120, 250, 1000])
    p.add_argument("--phis", type=float, nargs="+", default=[0.0, 0.3, 0.5, 0.8, 0.9])
    p.add_argument("--reps", type=int, default=20_000)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    rng = np.random.default_rng(args.seed)
    burn = 400
    print("| T | phi | T bias, Yule-Walker | theory | T bias, corrected |")
    print("| --- | --- | --- | --- | --- |")
    for t in args.lengths:
        for phi in args.phis:
            e = rng.standard_normal((args.reps, t + burn))
            x = signal.lfilter([1.0], [1.0, -phi], e, axis=1)[:, burn:]
            d = x - x.mean(axis=1, keepdims=True)
            r = (d[:, 1:] * d[:, :-1]).sum(axis=1) / (d * d).sum(axis=1)
            corrected = (t * r + 1.0) / (t - 4.0)
            print(
                f"| {t:,} | {phi:.1f} | {t * (r.mean() - phi):+.2f} | {-(1 + 4 * phi):+.2f} "
                f"| {t * (corrected.mean() - phi):+.2f} |"
            )


if __name__ == "__main__":
    main()
