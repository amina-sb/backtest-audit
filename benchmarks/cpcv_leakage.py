"""Edge faked by overlapping labels, with and without purging.

Returns are i.i.d. normal noise, so no strategy has an edge. Row i's label is
the sum of the next ``h`` returns. The model predicts each test row with the
label of the nearest training row in time, which is what any model does with a
feature that drifts slowly (a long moving average, a volatility regime), and
the strategy trades the next bar on the sign of that prediction. For each
label horizon the script prints a Markdown table of the mean per-bar Sharpe
ratio of the CPCV paths (with its standard error over the simulated samples),
the share of losing paths and the share of non-test rows left for training,
for plain combinatorial CV and for purged CV.
Used for docs/design.md, section 11.

    python benchmarks/cpcv_leakage.py
    python benchmarks/cpcv_leakage.py --samples 1000 --rows 1200
"""

from __future__ import annotations

import argparse

import numpy as np

from backtest_audit import CombinatorialPurgedCV


def mean_path_sharpe(
    rng: np.random.Generator, cv: CombinatorialPurgedCV, t: int, h: int
) -> tuple[float, float]:
    r = rng.normal(0.0, 0.01, size=t + h)
    cum = np.concatenate(([0.0], np.cumsum(r)))
    rows = np.arange(t)
    label = cum[rows + 1 + h] - cum[rows + 1]
    test_returns = []
    for s in cv.splits(t):
        nearest = s.train[np.abs(s.test[:, None] - s.train[None, :]).argmin(axis=1)]
        test_returns.append(np.sign(label[nearest]) * r[s.test + 1])
    paths = cv.paths(t, test_returns)
    return paths.mean_sharpe, paths.prob_loss


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--samples", type=int, default=200)
    parser.add_argument("--rows", type=int, default=600)
    parser.add_argument("--groups", type=int, default=10)
    parser.add_argument("--test-groups", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    print(
        f"T = {args.rows}, N = {args.groups}, k = {args.test_groups}, "
        f"{args.samples} samples per row\n"
    )
    print("| label horizon | CV | mean path SR (per bar) | losing paths | training rows kept |")
    print("|---:|---|---:|---:|---:|")
    for h in (5, 20, 50):
        for name, horizon in (("plain", 0), ("purged", h)):
            cv = CombinatorialPurgedCV(args.groups, args.test_groups, horizon=horizon)
            rng = np.random.default_rng(args.seed)
            res = np.array([mean_path_sharpe(rng, cv, args.rows, h) for _ in range(args.samples)])
            sr, loss = res.mean(axis=0)
            se = res[:, 0].std(ddof=1) / np.sqrt(args.samples)
            kept = np.mean([s.train.size / (args.rows - s.test.size) for s in cv.splits(args.rows)])
            print(f"| {h} | {name} | {sr:.3f} +/- {se:.3f} | {loss:.0%} | {kept:.0%} |")


if __name__ == "__main__":
    main()
