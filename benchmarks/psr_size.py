"""Size of the PSR test by standard error, i.i.d. and HAC with both bandwidth rules.

The PSR of an estimated Sharpe ratio against its own true value should exceed
0.95 on 5% of paths: that is how often the audit grades a strategy as more
certain than it is. For each return process this simulates paths with a known
per-period Sharpe ratio and prints the share of paths with
``Phi((SR_hat - SR) / se) > 0.95`` for the i.i.d. error (with skew and
kurtosis) and the HAC error with the Andrews and Newey-West bandwidths, the
three errors ``audit_overfitting`` can grade with. A second table gives the
median ratio of each HAC error to the i.i.d. one and the share of paths above
1.2, where the serial-dependence check warns. Used for docs/design.md,
section 5.

    python benchmarks/psr_size.py
    python benchmarks/psr_size.py --paths 400
"""

from __future__ import annotations

import argparse
import math

import numpy as np
from se_ratio import Generator, garch, overlapping

from backtest_audit import sharpe_hac_standard_error
from backtest_audit.sharpe import probabilistic_sharpe_ratio, sharpe_standard_error
from backtest_audit.stats import return_moments

# (name, generator, unconditional standard deviation, per-period Sharpe ratio, T)
CASES: list[tuple[str, Generator, float, float, int]] = [
    ("i.i.d. normal", lambda rng, t: rng.standard_normal(t), 1.0, 0.05, 1_000),
    ("MA 20", overlapping(20), math.sqrt(20.0), 0.05, 1_000),
    ("GARCH(1, 1)", garch, 1.0, 0.05, 1_000),
    ("GARCH(1, 1)", garch, 1.0, 0.5, 1_000),
    ("GARCH(1, 1)", garch, 1.0, 0.5, 5_000),
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--paths", type=int, default=2_000)
    parser.add_argument("--seed", type=int, default=11)
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)

    size_rows, ratio_rows = [], []
    for name, gen, sd, sr, t in CASES:
        hits = np.zeros(3)
        ratios = np.empty((args.paths, 2))
        for k in range(args.paths):
            x = gen(rng, t) + sr * sd
            mo = return_moments(x)
            errors = (
                sharpe_standard_error(mo.sharpe, t, skew=mo.skew, kurtosis=mo.kurtosis),
                sharpe_hac_standard_error(x),
                sharpe_hac_standard_error(x, bandwidth="newey_west"),
            )
            for i, se in enumerate(errors):
                psr = probabilistic_sharpe_ratio(mo.sharpe, t, benchmark=sr, standard_error=se)
                hits[i] += psr > 0.95
            ratios[k] = errors[1] / errors[0], errors[2] / errors[0]
        label = f"| {name} | {sr:g} | {t:,} |"
        size_rows.append(f"{label} " + " | ".join(f"{h / args.paths:.1%}" for h in hits) + " |")
        med = np.median(ratios, axis=0)
        above = np.mean(ratios > 1.2, axis=0)
        ratio_rows.append(
            f"{label} {med[0]:.2f} ({above[0]:.1%}) | {med[1]:.2f} ({above[1]:.1%}) |"
        )

    print("PSR against the true Sharpe ratio above 0.95")
    print("| Returns | SR per period | T | i.i.d. | HAC, Andrews | HAC, Newey-West |")
    print("| --- | --- | --- | --- | --- | --- |")
    print("\n".join(size_rows))
    print("\nHAC / i.i.d. standard error, median (share above 1.2)")
    print("| Returns | SR per period | T | Andrews | Newey-West |")
    print("| --- | --- | --- | --- | --- |")
    print("\n".join(ratio_rows))


if __name__ == "__main__":
    main()
