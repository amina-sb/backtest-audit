"""HAC Sharpe-ratio standard error by bandwidth rule, against the simulated error.

For each return process and length, simulates many paths with a known
per-period Sharpe ratio, takes the standard deviation of the estimated Sharpe
ratios as the true standard error, and prints the median and the 10th / 90th
percentiles of the estimated error over the true one for the Andrews (1991)
AR(1) plug-in, the Newey & West (1994) bandwidth with their pilot for the QS
kernel, floor(4 (T / 100)^(2/25)), and with the longer default pilot of
newey_west_bandwidth, floor(12 (T / 100)^(2/9)). Used for docs/design.md,
section 2.

    python benchmarks/hac_bandwidth.py
    python benchmarks/hac_bandwidth.py --paths 400 --lengths 250 1000
"""

from __future__ import annotations

import argparse
import math

import numpy as np
from se_ratio import Generator, ar1, garch, overlapping

from backtest_audit import sharpe_hac_standard_error
from backtest_audit.hac import _sharpe_influence, newey_west_bandwidth
from backtest_audit.stats import sharpe_ratio

# (generator, unconditional standard deviation)
PROCESSES: dict[str, tuple[Generator, float]] = {
    "i.i.d. normal": (lambda rng, t: rng.standard_normal(t), 1.0),
    "AR(1), 0.5": (ar1(0.5), 1.0 / math.sqrt(0.75)),
    "MA 5": (overlapping(5), math.sqrt(5.0)),
    "MA 20": (overlapping(20), math.sqrt(20.0)),
    "GARCH(1, 1)": (garch, 1.0),
}


def qs_pilot(t: int) -> int:
    return int(4.0 * (t / 100.0) ** (2.0 / 25.0))


def estimates(x: np.ndarray) -> tuple[float, float, float]:
    qs_bw = newey_west_bandwidth(_sharpe_influence(x), pilot_lags=qs_pilot(x.size))
    return (
        sharpe_hac_standard_error(x),
        sharpe_hac_standard_error(x, bandwidth=qs_bw),
        sharpe_hac_standard_error(x, bandwidth="newey_west"),
    )


def summary(ratios: np.ndarray) -> str:
    lo, mid, hi = np.percentile(ratios, [10, 50, 90])
    return f"{mid:.2f} ({lo:.2f}-{hi:.2f})"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    p.add_argument("--paths", type=int, default=1_000)
    p.add_argument("--lengths", type=int, nargs="+", default=[250, 1_000, 5_000])
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    rng = np.random.default_rng(args.seed)
    print(
        "| Returns | SR per period | T | Andrews | Newey-West, QS pilot | Newey-West |\n"
        "| --- | --- | --- | --- | --- | --- |"
    )
    for name, (gen, sd) in PROCESSES.items():
        for sr in (0.05, 0.5) if name.startswith("GARCH") else (0.05,):
            for t in args.lengths:
                srs = np.empty(args.paths)
                est = np.empty((args.paths, 3))
                for i in range(args.paths):
                    x = gen(rng, t) + sr * sd
                    srs[i] = sharpe_ratio(x)
                    est[i] = estimates(x)
                ratios = est / srs.std(ddof=1)
                cells = " | ".join(summary(ratios[:, k]) for k in range(3))
                print(f"| {name} | {sr} | {t:,} | {cells} |", flush=True)


if __name__ == "__main__":
    main()
