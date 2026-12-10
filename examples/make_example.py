"""Generate the bundled example: a cross-sectional momentum search on synthetic stocks.

A researcher tries 24 look-back windows of a daily-rebalanced, dollar-neutral
momentum strategy on 12 stocks over four years and keeps the best one. The
stocks share a market factor and carry a slow, persistent drift that momentum
can partly capture, so there is a real but modest edge. One stock lists
during the sample and two delist, so the universe changes over time.

Usage::

    python examples/make_example.py [OUTPUT_DIR]   # default: examples/data

Only NumPy is needed. ``tests/test_example.py`` regenerates the data and
checks it against the committed files to the last printed digit.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

SEED = 20240611
N_ASSETS = 12
N_BARS = 1_008  # four years of trading days
WARM_UP = 120  # history generated before the first recorded bar
LOOKBACKS = tuple(range(5, 125, 5))  # 24 configurations tried
START = "2021-01-04"

# (asset, first listed bar, last listed bar) in recorded-bar coordinates
LISTED = {9: (260, N_BARS - 1), 10: (0, 640), 11: (0, 850)}


def _dates() -> list[str]:
    first = np.busday_offset(START, 0, roll="forward")
    return [str(d) for d in np.busday_offset(first, np.arange(N_BARS), roll="forward")]


def simulate(seed: int = SEED) -> dict[str, NDArray[Any]]:
    """Daily returns, prices, a listing mask, volatility and dollar volume."""
    rng = np.random.default_rng(seed)
    total = WARM_UP + N_BARS
    vol = rng.uniform(0.012, 0.03, size=N_ASSETS)
    beta = rng.uniform(0.6, 1.2, size=N_ASSETS)
    market = rng.normal(0.0003, 0.009, size=total)

    # Persistent drift: AR(1) with a half-life of about 140 days. Its effect on
    # the expected daily return has a standard deviation of 6% of the stock's
    # volatility, which momentum captures with an annual Sharpe ratio near 1.5.
    drift = np.empty((total, N_ASSETS))
    drift[0] = rng.normal(size=N_ASSETS)
    phi = 0.995
    for t in range(1, total):
        drift[t] = phi * drift[t - 1] + np.sqrt(1 - phi**2) * rng.normal(size=N_ASSETS)
    idio = rng.normal(size=(total, N_ASSETS)) * vol
    returns = beta * market[:, None] + idio + 0.06 * vol * drift

    listed = np.ones((total, N_ASSETS), dtype=bool)
    for i, (first, last) in LISTED.items():
        listed[: WARM_UP + first, i] = False
        listed[WARM_UP + last + 1 :, i] = False
    returns[~listed] = np.nan

    prices = 40.0 * np.exp(np.nancumsum(returns, axis=0))
    prices[~listed] = np.nan
    adv = rng.lognormal(np.log(1.5e8), 0.7, size=N_ASSETS)
    return {"returns": returns, "prices": prices, "listed": listed, "vol": vol, "adv": adv}


def momentum_weights(
    returns: NDArray[np.float64], listed: NDArray[np.bool_], lookback: int
) -> NDArray[np.float64]:
    """Dollar-neutral weights from the cross-sectional rank of the trailing return.

    Decided at the close of each bar from returns up to that bar. Only stocks
    with a full look-back of listed history take a position; weights are
    demeaned ranks scaled to a gross exposure of 1. Delistings are announced
    in advance, so a stock is dropped at the close of its last listed bar.
    """
    total, n = returns.shape
    tradable = listed & np.vstack([listed[1:], np.ones((1, n), dtype=bool)])
    csum = np.vstack([np.zeros(n), np.nancumsum(returns, axis=0)])
    trailing = csum[lookback:] - csum[:-lookback]  # sum of returns over (t - L, t]
    history = np.vstack([np.zeros(n), np.cumsum(listed, axis=0)])
    eligible = tradable[lookback - 1 :] & (history[lookback:] - history[:-lookback] == lookback)

    w = np.zeros((total, n))
    for row, (score, ok) in enumerate(zip(trailing, eligible, strict=True)):
        if ok.sum() < 4:
            continue
        ranks = np.argsort(np.argsort(score[ok])).astype(float)
        centred = ranks - ranks.mean()
        w[row + lookback - 1, ok] = centred / np.abs(centred).sum()
    return w


def build(seed: int = SEED) -> dict[str, NDArray[np.float64]]:
    """Every table of the example, trimmed to the recorded bars."""
    sim = simulate(seed)
    r, listed = sim["returns"], sim["listed"]
    held = np.nan_to_num(r)
    trials = np.empty((N_BARS, len(LOOKBACKS)))
    weights = {}
    for j, lookback in enumerate(LOOKBACKS):
        w = momentum_weights(r, listed, lookback)
        weights[lookback] = w[WARM_UP:]
        pnl = np.zeros(w.shape[0])
        pnl[1:] = (w[:-1] * held[1:]).sum(axis=1)
        trials[:, j] = pnl[WARM_UP:]

    best = int(np.argmax(trials.mean(axis=0) / trials.std(axis=0, ddof=1)))
    return {
        "returns": r[WARM_UP:],
        "prices": sim["prices"][WARM_UP:],
        "trials": trials,
        "positions": weights[LOOKBACKS[best]],
        "vol": sim["vol"][None, :],
        "adv": sim["adv"][None, :],
    }


def _write(
    path: Path, values: NDArray[np.float64], columns: list[str], fmt: str, dates: bool
) -> None:
    lines = [("date," if dates else "") + ",".join(columns)]
    labels = _dates() if dates else [None] * values.shape[0]
    for label, row in zip(labels, values, strict=True):
        cells = ["" if np.isnan(x) else format(x, fmt) for x in row]
        lines.append((f"{label}," if dates else "") + ",".join(cells))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write(out_dir: Path, seed: int = SEED) -> None:
    """Write the example's CSV files to ``out_dir``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    tables = build(seed)
    assets = [f"S{i + 1:02d}" for i in range(N_ASSETS)]
    configs = [f"mom_{k}" for k in LOOKBACKS]
    _write(out_dir / "trials.csv", tables["trials"], configs, ".7f", dates=True)
    _write(out_dir / "returns.csv", tables["returns"], assets, ".6f", dates=True)
    _write(out_dir / "positions.csv", tables["positions"], assets, ".6f", dates=True)
    _write(out_dir / "prices.csv", tables["prices"], assets, ".2f", dates=True)
    _write(out_dir / "volatility.csv", tables["vol"], assets, ".4f", dates=False)
    _write(out_dir / "dollar_volume.csv", tables["adv"], assets, ".0f", dates=False)


if __name__ == "__main__":
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / "data"
    write(target)
    print(f"wrote example data to {target}")
