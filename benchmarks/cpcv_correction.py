"""Pass rate of the CPCV ensemble PSR with and without the Nadeau-Bengio correction.

Each row cross-validates a model with purged CPCV on simulated data and counts
how often ``cpcv_psr`` passes (PSR >= 0.95), uncorrected and with
``cpcv_correction="nadeau_bengio"``. Rows with ``beta = 0`` measure the size
(nominal 5%); the others the power that the correction costs.

* ``linear``: least squares on a slow AR(1) predictor plus eight useless
  features, trading the sign of the forecast of the next 10-bar return
  (the model of ``benchmarks/cpcv_grades.py``); ``N`` groups, ``k`` tested.
* ``sign of mean``: always long or always short, by the sign of the mean
  training label; it learns nothing but its direction.
* ``nearest neighbour``: the leaky model of ``benchmarks/cpcv_leakage.py`` on
  noise, purged, so that it has no edge left.

Used for docs/design.md, section 11.

    python benchmarks/cpcv_correction.py
    python benchmarks/cpcv_correction.py --samples 2000
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from functools import partial

import numpy as np

from backtest_audit import CombinatorialPurgedCV, audit_backtest
from backtest_audit.cpcv import CPCVPaths


def linear(
    rng: np.random.Generator,
    beta: float,
    n_groups: int = 8,
    n_test_groups: int = 2,
    sign_of_mean: bool = False,
    n: int = 1_500,
    h: int = 10,
) -> CPCVPaths:
    x = np.zeros(n)
    e = rng.normal(size=n)
    for t in range(1, n):
        x[t] = 0.95 * x[t - 1] + e[t]
    r = beta * np.r_[0.0, x[:-1]] + rng.normal(0.0, 0.01, n)
    features = np.column_stack([x, rng.normal(size=(n, 8))])
    rows = np.arange(n - h)
    cum = np.concatenate(([0.0], np.cumsum(r)))
    label = cum[rows + 1 + h] - cum[rows + 1]
    cv = CombinatorialPurgedCV(n_groups=n_groups, n_test_groups=n_test_groups, horizon=h, embargo=5)
    test_returns = []
    for s in cv.splits(rows.size):
        if sign_of_mean:
            position = np.full(s.test.size, np.sign(label[s.train].mean()))
        else:
            coef, *_ = np.linalg.lstsq(features[s.train], label[s.train], rcond=None)
            position = np.sign(features[s.test] @ coef)
        test_returns.append(position * r[s.test + 1])
    return cv.paths(rows.size, test_returns)


def nearest_neighbour(rng: np.random.Generator, n: int = 600, h: int = 20) -> CPCVPaths:
    r = rng.normal(0.0, 0.01, size=n + h)
    cum = np.concatenate(([0.0], np.cumsum(r)))
    rows = np.arange(n)
    label = cum[rows + 1 + h] - cum[rows + 1]
    cv = CombinatorialPurgedCV(n_groups=10, n_test_groups=2, horizon=h)
    test_returns = []
    for s in cv.splits(n):
        nearest = s.train[np.abs(s.test[:, None] - s.train[None, :]).argmin(axis=1)]
        test_returns.append(np.sign(label[nearest]) * r[s.test + 1])
    return cv.paths(n, test_returns)


def pass_rates(make: Callable[[np.random.Generator], CPCVPaths], samples: int, seed: int) -> str:
    rng = np.random.default_rng(seed)
    plain, corrected, factors = [], [], []
    for _ in range(samples):
        paths = make(rng)
        a = audit_backtest(cpcv_paths=paths).cpcv
        b = audit_backtest(cpcv_paths=paths, cpcv_correction="nadeau_bengio").cpcv
        assert a is not None and b is not None
        plain.append(a.psr >= 0.95)
        corrected.append(b.psr >= 0.95)
        factors.append(b.correction_factor)
    f = np.array(factors)
    return (
        f"{np.mean(plain):.1%} | {np.mean(corrected):.1%} | {np.median(f):.2f} | "
        f"{np.mean(f < 1.0):.0%}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--samples", type=int, default=500)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    rows: list[tuple[str, str, Callable[[np.random.Generator], CPCVPaths]]] = [
        ("linear, N = 8, k = 2", "0", partial(linear, beta=0.0)),
        ("linear, N = 6, k = 2", "0", partial(linear, beta=0.0, n_groups=6)),
        ("linear, N = 10, k = 3", "0", partial(linear, beta=0.0, n_groups=10, n_test_groups=3)),
        ("sign of mean, N = 8, k = 2", "0", partial(linear, beta=0.0, sign_of_mean=True)),
        ("nearest neighbour, purged", "0", nearest_neighbour),
        ("linear, N = 8, k = 2", "0.0001", partial(linear, beta=0.0001)),
        ("linear, N = 8, k = 2", "0.0002", partial(linear, beta=0.0002)),
        ("linear, N = 8, k = 2", "0.0004", partial(linear, beta=0.0004)),
        (
            "linear, N = 10, k = 3",
            "0.0002",
            partial(linear, beta=0.0002, n_groups=10, n_test_groups=3),
        ),
    ]
    print(f"cpcv_psr pass rate, {args.samples} samples per row\n")
    print("| model | beta | uncorrected | Nadeau-Bengio | median factor | factor < 1 |")
    print("|---|---:|---:|---:|---:|---:|")
    for name, beta, make in rows:
        print(f"| {name} | {beta} | {pass_rates(make, args.samples, args.seed)} |", flush=True)


if __name__ == "__main__":
    main()
