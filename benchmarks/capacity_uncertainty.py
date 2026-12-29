"""Spread of capacity under per-asset errors in volatility and volume, by universe size.

Each universe has ``N`` assets with 2% daily volatility and daily dollar
volume drawn lognormally around $50m (log sd ``--liquidity-spread``, 1 by
default: a realistic spread of liquidity across a universe). Returns are
partly predicted by a persistent AR(1) signal per asset, and the strategy
holds the signal scaled to unit gross exposure. For each ``N`` the script
draws per-asset errors with log sd 0.25 on volatility and 0.5 on volume
(``--volatility-error``, ``--volume-error``) and prints the effective number
of assets, the median break-even capital and its 5-95% band as multiples of
the nominal one, and the large-universe approximation
(``CapacityUncertainty.break_even_approximation``). Used for docs/design.md,
section 8.

    python benchmarks/capacity_uncertainty.py
    python benchmarks/capacity_uncertainty.py --liquidity-spread 0
"""

from __future__ import annotations

import argparse
import math

import numpy as np

from backtest_audit import SlippageModel, capacity_uncertainty

VOL = 0.02
DOLLAR_VOLUME = 5e7


def universe(
    rng: np.random.Generator, n_assets: int, bars: int, liquidity_spread: float
) -> tuple[np.ndarray, np.ndarray, SlippageModel]:
    phi, edge = 0.9, 0.05
    s = np.empty((bars, n_assets))
    s[0] = rng.standard_normal(n_assets)
    shocks = rng.standard_normal((bars, n_assets)) * math.sqrt(1.0 - phi**2)
    for t in range(1, bars):
        s[t] = phi * s[t - 1] + shocks[t]
    r = VOL * rng.standard_normal((bars, n_assets))
    r[1:] += edge * VOL * s[:-1]
    w = s / np.abs(s).sum(axis=1, keepdims=True)
    adv = DOLLAR_VOLUME * rng.lognormal(0.0, liquidity_spread, size=n_assets)
    return w, r, SlippageModel(spread=2e-4, volatility=VOL, dollar_volume=adv)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--sizes", type=int, nargs="+", default=[1, 5, 20, 100, 500])
    parser.add_argument("--bars", type=int, default=2_520)
    parser.add_argument("--draws", type=int, default=4_000)
    parser.add_argument("--volatility-error", type=float, default=0.25)
    parser.add_argument("--volume-error", type=float, default=0.5)
    parser.add_argument("--liquidity-spread", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    print(
        f"log sd {args.volatility_error:g} on volatility, {args.volume_error:g} on volume, "
        f"liquidity spread {args.liquidity_spread:g}, {args.draws} draws, {args.bars} bars"
    )
    print(
        "      N  eff. assets  median / nominal    5% - 95% / nominal   approx. median  approx. 90%"
    )
    rng = np.random.default_rng(args.seed)
    for n in args.sizes:
        w, r, model = universe(rng, n, args.bars, args.liquidity_spread)
        res = capacity_uncertainty(
            w,
            r,
            model,
            volatility_error=args.volatility_error,
            volume_error=args.volume_error,
            n_draws=args.draws,
            seed=rng,
        )
        nominal = res.nominal_break_even_capital
        lo, mid, hi = np.quantile(res.break_even_capital, [0.05, 0.5, 0.95]) / nominal
        center, log_sd = res.break_even_approximation()
        a_lo, a_hi = (center * math.exp(z * log_sd) / nominal for z in (-1.645, 1.645))
        print(
            f"  {n:5d}  {res.effective_assets:11.1f}  {mid:16.2f}  {lo:9.2f} - {hi:9.2f}"
            f"  {center / nominal:15.2f}  {a_lo:5.2f} - {a_hi:4.2f}"
        )


if __name__ == "__main__":
    main()
