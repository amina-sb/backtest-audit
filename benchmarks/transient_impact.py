"""Capacity under decaying market impact, by decay kernel and trading style.

Ten assets with 2% daily volatility and $50m of daily volume earn returns that
a persistent AR(1) signal partly predicts. Three strategies trade the signal:
its sign (trades flip often), the signal itself scaled to unit gross exposure,
and a 10-day exponential average of that (trades come in runs, as when a
position is built over several days). For each, the break-even capital and
the capacity at an annualised net Sharpe ratio of 1 are printed with the
impact of a trade gone by the next bar, and as a multiple of that for impact
half-lives of 1, 5 and 20 bars, or with ``--kernel power`` for power-law
decay ``(1 + lag) ** -gamma`` with gamma 0.5, 1 and 2. Used for
docs/design.md, section 8.

    python benchmarks/transient_impact.py
    python benchmarks/transient_impact.py --kernel power
    python benchmarks/transient_impact.py --seeds 20 --bars 5040
"""

from __future__ import annotations

import argparse
from dataclasses import replace

import numpy as np

from backtest_audit import SlippageModel, capacity_curve

N_ASSETS = 10
VOL = 0.02
DOLLAR_VOLUME = 5e7
KERNELS = {
    "exponential": ("h", "impact_half_life", (1.0, 5.0, 20.0)),
    "power": ("g", "impact_decay_exponent", (0.5, 1.0, 2.0)),
}


def market(
    rng: np.random.Generator, bars: int, phi: float, edge: float
) -> tuple[np.ndarray, np.ndarray]:
    """Signal ``s`` (unit variance) and returns ``r[t + 1] = edge * VOL * s[t] + noise``."""
    s = np.empty((bars, N_ASSETS))
    s[0] = rng.standard_normal(N_ASSETS)
    shocks = rng.standard_normal((bars, N_ASSETS)) * np.sqrt(1.0 - phi**2)
    for t in range(1, bars):
        s[t] = phi * s[t - 1] + shocks[t]
    r = VOL * rng.standard_normal((bars, N_ASSETS))
    r[1:] += edge * VOL * s[:-1]
    return s, r


def strategies(s: np.ndarray) -> dict[str, np.ndarray]:
    def unit_gross(w: np.ndarray) -> np.ndarray:
        return w / np.abs(w).sum(axis=1, keepdims=True)

    smooth = np.empty_like(s)
    smooth[0] = s[0]
    alpha = 2.0 / 11.0
    for t in range(1, len(s)):
        smooth[t] = smooth[t - 1] + alpha * (s[t] - smooth[t - 1])
    return {
        "sign": unit_gross(np.sign(s)),
        "signal": unit_gross(s),
        "smoothed": unit_gross(smooth),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    p.add_argument("--seeds", type=int, default=10)
    p.add_argument("--bars", type=int, default=2_520)
    p.add_argument("--phi", type=float, default=0.9, help="persistence of the signal")
    p.add_argument("--edge", type=float, default=0.05, help="signal loading of returns")
    p.add_argument("--kernel", choices=sorted(KERNELS), default="exponential")
    args = p.parse_args()
    label, param, values = KERNELS[args.kernel]

    model = SlippageModel(fixed_bps=0.5, spread=0.0002, volatility=VOL, dollar_volume=DOLLAR_VOLUME)
    grid = [1e6]
    rows: dict[str, list[list[float]]] = {}
    for seed in range(args.seeds):
        s, r = market(np.random.default_rng(seed), args.bars, args.phi, args.edge)
        for name, w in strategies(s).items():
            curves = [capacity_curve(w, r, model, capitals=grid)]
            curves += [
                capacity_curve(w, r, replace(model, **{param: v}), capitals=grid) for v in values
            ]
            gross = curves[0].gross_sharpe_annualized
            be = [c.break_even_capital for c in curves]
            cap = [c.capacity(1.0) for c in curves]
            rows.setdefault(name, []).append([gross, *be, *cap])

    k = len(values) + 1
    print(f"{args.seeds} seeds, {args.bars} bars, phi = {args.phi}, edge = {args.edge}")
    head = "".join(f"  {label}={v:<5g}" for v in values)
    print(f"{'strategy':<10} {'gross SR':>8}  {'break-even':>11}{head}  {'cap @ SR 1':>11}{head}")
    for name, table in rows.items():
        a = np.median(np.asarray(table), axis=0)
        bes, caps = a[1 : 1 + k], a[1 + k :]
        be_rel = "".join(f"  {x / bes[0]:7.2f}" for x in bes[1:])
        cap_rel = "".join(f"  {x / caps[0]:7.2f}" for x in caps[1:])
        line = f"{name:<10} {a[0]:8.2f}  {bes[0] / 1e6:9.1f}m{be_rel}"
        print(f"{line}  {caps[0] / 1e6:9.1f}m{cap_rel}")
    print(f"medians over seeds; {label}= columns are multiples of the one-bar figure")


if __name__ == "__main__":
    main()
