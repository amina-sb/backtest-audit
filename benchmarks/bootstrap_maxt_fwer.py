"""Family-wise error of the max-T haircuts when the normal model is wrong.

Every configuration has a true Sharpe ratio of zero; the script prints the
share of paths on which any of them has an adjusted p-value below 0.05. A
procedure that controls the family-wise error rate stays at or below 5%.

Families (``T`` bars each, correlation 0.5 between configurations unless noted):

* normal: i.i.d. normal returns, where every method's assumptions hold;
* overlapping: 5-bar overlapping returns (a 5-bar holding period rebalanced
  every bar), positively autocorrelated up to lag 4;
* GARCH, t(5): volatility clustering from a common GARCH(1, 1) variance
  (persistence 0.95) and multivariate t innovations with 5 degrees of freedom;
* lead-lag: 10 independent signals, each traded at 5 delays. The delayed copies
  are uncorrelated bar by bar, but their Sharpe ratios are almost identical, so
  the family behaves like 10 tests rather than 50.

Methods: Holm and the Gaussian max-T on ``t = SR sqrt(T)`` (the default
standard error), the Gaussian max-T on HAC-studentized statistics, and the
bootstrap max-T with the data-driven block length (and a fixed one of 10 bars
on the lead-lag family). Used for docs/design.md, section 4, "Bootstrap max-T".

    python benchmarks/bootstrap_maxt_fwer.py
    python benchmarks/bootstrap_maxt_fwer.py --paths 1000 --boot 999
"""

from __future__ import annotations

import argparse
import sys
import time
from collections.abc import Callable

import numpy as np

from backtest_audit import (
    adjust_pvalues,
    bootstrap_maxt_adjusted_pvalues,
    maxt_adjusted_pvalues,
    sharpe_hac_standard_error,
    sharpe_pvalues,
)

N = 20
RHO = 0.5


def correlated_normal(rng: np.random.Generator, t: int, n: int = N) -> np.ndarray:
    return np.sqrt(RHO) * rng.standard_normal((t, 1)) + np.sqrt(1 - RHO) * rng.standard_normal(
        (t, n)
    )


def normal(rng: np.random.Generator, t: int) -> np.ndarray:
    return correlated_normal(rng, t)


def overlapping(rng: np.random.Generator, t: int) -> np.ndarray:
    e = correlated_normal(rng, t + 4)
    c = np.cumsum(e, axis=0)
    return c[4:] - np.vstack([np.zeros((1, N)), c[:-5]])


def garch_t5(rng: np.random.Generator, t: int) -> np.ndarray:
    nu = 5.0
    z = correlated_normal(rng, t) / np.sqrt(rng.chisquare(nu, size=(t, 1)) / (nu - 2.0))
    omega, alpha, beta = 0.05, 0.10, 0.85
    var = np.empty(t)
    v = omega / (1.0 - alpha - beta)
    for i in range(t):
        var[i] = v
        v = omega + alpha * v * z[i, 0] ** 2 + beta * v
    return np.sqrt(var)[:, None] * z


def lead_lag(rng: np.random.Generator, t: int) -> np.ndarray:
    e = rng.standard_normal((t + 4, 10))
    return np.hstack([e[4 - lag : t + 4 - lag] for lag in range(5)])


FAMILIES: tuple[tuple[str, Callable[[np.random.Generator, int], np.ndarray]], ...] = (
    ("normal", normal),
    ("overlapping 5-bar returns", overlapping),
    ("GARCH(1, 1), t(5)", garch_t5),
    ("lead-lag, 10 signals x 5 delays", lead_lag),
)
METHODS = ("holm", "maxt", "maxt, HAC t", "bootstrap maxt", "bootstrap maxt, b = 10")


def adjusted(m: np.ndarray, method: str, boot: int, seed: int) -> np.ndarray:
    t = m.shape[0]
    sr = m.mean(axis=0) / m.std(axis=0, ddof=1)
    if method == "holm":
        return adjust_pvalues(sharpe_pvalues(sr, t), "holm")
    if method.startswith("maxt"):
        if method == "maxt":
            stat = sr * np.sqrt(t)
        else:
            stat = sr / np.array([sharpe_hac_standard_error(c) for c in m.T])
        return maxt_adjusted_pvalues(stat, np.corrcoef(m, rowvar=False), seed=seed)
    block = 10 if method.endswith("b = 10") else None
    return bootstrap_maxt_adjusted_pvalues(m, n_boot=boot, block_length=block, seed=seed)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--paths", type=int, default=300)
    p.add_argument("--obs", type=int, default=1_000)
    p.add_argument("--boot", type=int, default=499)
    p.add_argument("--seed", type=int, default=11)
    args = p.parse_args()

    print(f"T = {args.obs}, {args.paths} paths, B = {args.boot}, FWER at 5%\n")
    print("| family | " + " | ".join(METHODS) + " |")
    print("|---|" + "---:|" * len(METHODS))
    for name, simulate in FAMILIES:
        start = time.perf_counter()
        rng = np.random.default_rng(args.seed)
        methods = [mt for mt in METHODS if "b = 10" not in mt or name.startswith("lead-lag")]
        hits = dict.fromkeys(methods, 0)
        for i in range(args.paths):
            m = simulate(rng, args.obs)
            for method in methods:
                hits[method] += bool(np.any(adjusted(m, method, args.boot, seed=i) < 0.05))
        cells = [f"{hits[mt] / args.paths:.1%}" if mt in hits else "-" for mt in METHODS]
        print(f"| {name} | " + " | ".join(cells) + " |", flush=True)
        print(f"{name}: {time.perf_counter() - start:.0f} s", file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
