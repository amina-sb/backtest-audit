"""How often the report card's CPCV section passes, warns and fails.

Two experiments, each printed as a Markdown table of grade frequencies for the
two checks (``cpcv_psr``, ``cpcv_losing_paths``) and the section.

1. A linear model on a slow AR(1) predictor plus eight useless features, as in
   the README example: ``r[t + 1] = beta * x[t] + noise``, labels are the next
   10-bar return, purged CV with ``N = 8, k = 2`` (7 paths) and a 5-bar
   embargo. ``beta = 0`` is a model with no edge.
2. The leaky nearest-neighbour model of ``benchmarks/cpcv_leakage.py`` on pure
   noise with 20-bar labels, under plain and purged CV: the section grades
   what it is given, so a leak that survives into the paths is graded as skill.

Used for docs/design.md, section 11.

    python benchmarks/cpcv_grades.py
    python benchmarks/cpcv_grades.py --samples 2000
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from functools import partial

import numpy as np

from backtest_audit import CombinatorialPurgedCV, audit_backtest
from backtest_audit.cpcv import CPCVPaths


def linear_model(rng: np.random.Generator, beta: float, n: int = 1_500, h: int = 10) -> CPCVPaths:
    x = np.zeros(n)
    e = rng.normal(size=n)
    for t in range(1, n):
        x[t] = 0.95 * x[t - 1] + e[t]
    r = beta * np.r_[0.0, x[:-1]] + rng.normal(0.0, 0.01, n)
    features = np.column_stack([x, rng.normal(size=(n, 8))])
    rows = np.arange(n - h)
    cum = np.concatenate(([0.0], np.cumsum(r)))
    label = cum[rows + 1 + h] - cum[rows + 1]
    cv = CombinatorialPurgedCV(n_groups=8, n_test_groups=2, horizon=h, embargo=5)
    test_returns = []
    for s in cv.splits(rows.size):
        coef, *_ = np.linalg.lstsq(features[s.train], label[s.train], rcond=None)
        test_returns.append(np.sign(features[s.test] @ coef) * r[s.test + 1])
    return cv.paths(rows.size, test_returns)


def nearest_neighbour(
    rng: np.random.Generator, purged: bool, n: int = 600, h: int = 20
) -> CPCVPaths:
    r = rng.normal(0.0, 0.01, size=n + h)
    cum = np.concatenate(([0.0], np.cumsum(r)))
    rows = np.arange(n)
    label = cum[rows + 1 + h] - cum[rows + 1]
    cv = CombinatorialPurgedCV(n_groups=10, n_test_groups=2, horizon=h if purged else 0)
    test_returns = []
    for s in cv.splits(n):
        nearest = s.train[np.abs(s.test[:, None] - s.train[None, :]).argmin(axis=1)]
        test_returns.append(np.sign(label[nearest]) * r[s.test + 1])
    return cv.paths(n, test_returns)


def grade_shares(make: Callable[[np.random.Generator], CPCVPaths], samples: int, seed: int) -> str:
    rng = np.random.default_rng(seed)
    grades = []
    for _ in range(samples):
        sec = audit_backtest(cpcv_paths=make(rng)).section("cpcv")
        grades.append([c.grade for c in sec.checks] + [sec.grade])
    g = np.array(grades)
    cells = []
    for col in range(3):
        shares = [np.mean(g[:, col] == k) for k in ("pass", "warn", "fail")]
        cells.append(" / ".join(f"{v:.0%}" for v in shares))
    return " | ".join(cells)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--samples", type=int, default=500)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    header = "| cpcv_psr | cpcv_losing_paths | section |"
    rule = "|---:|---:|---:|"
    print(f"Grades as pass / warn / fail, {args.samples} samples per row\n")
    print("Linear model, T = 1,490, N = 8, k = 2, purged (10-bar labels), 5-bar embargo\n")
    print("| beta (per unit of x) | annualised SR of a perfect-sign trade " + header)
    print("|---:|---:" + rule)
    for beta in (0.0, 0.0001, 0.0002, 0.0004):
        # Sharpe ratio of trading sign(x) with the true beta: E|x| beta / sd(r).
        sd_x = 1.0 / np.sqrt(1.0 - 0.95**2)
        sr = beta * sd_x * np.sqrt(2.0 / np.pi) / 0.01 * np.sqrt(252.0)
        row = grade_shares(partial(linear_model, beta=beta), args.samples, args.seed)
        print(f"| {beta:g} | {sr:.2f} | {row} |")

    print("\nNearest-neighbour model on noise, T = 600, N = 10, k = 2, 20-bar labels\n")
    print("| CV " + header)
    print("|---" + rule)
    for name, purged in (("plain", False), ("purged", True)):
        row = grade_shares(partial(nearest_neighbour, purged=purged), args.samples, args.seed)
        print(f"| {name} | {row} |")


if __name__ == "__main__":
    main()
