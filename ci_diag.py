"""Temporary: why step-down max-T differs on the macOS arm64 wheel."""

import math

import numpy as np
from scipy.stats import norm

from backtest_audit import maxt_adjusted_pvalues
from backtest_audit.haircut import _tail_by_importance
from backtest_audit.trials import correlation_factor

np.show_config()
n, rho = 50, 0.9
c = np.full((n, n), rho) + (1 - rho) * np.eye(n)
f = correlation_factor(c)
print("factor shape", f.shape, "reconstruction", np.max(np.abs(f @ f.T - c)))

plain_rng, tail_rng = np.random.default_rng(0).spawn(2)
g = plain_rng.standard_normal((20_000, f.shape[1]))
z_blas = g @ f.T
z_ref = np.einsum("ij,kj->ik", g, f, optimize=False)
print("matmul vs einsum max diff", np.max(np.abs(z_blas - z_ref)))
print("empirical corr err", np.max(np.abs(np.corrcoef(z_blas, rowvar=False) - c)))
print("first draws", g[0, :3], z_blas[0, :3])

t = np.zeros(n)
t[0] = 6.0
for c2 in (2.0, 3.0):
    t[1] = c2
    vals = [maxt_adjusted_pvalues(t, c, step_down=True, n_draws=20_000, seed=s)[1] for s in range(20)]
    print(c2, "seeds 0-19 mean", np.mean(vals), "seed0", vals[0])

# importance sampler alone, subset = all but the strongest test
rng = np.random.default_rng(1)
w = rng.standard_normal((20_000, f.shape[1])) @ f.T
cov = f @ f.T
sub = np.arange(1, n)
for c2 in (2.0, 3.0):
    est = [_tail_by_importance(c2, sub, w, cov, rng, two_sided=True) for _ in range(5)]
    print("IS", c2, est)
u = rng.uniform(size=5)
print("isf", norm.isf(0.5 * u * 2 * norm.sf(3.0)), math.erfc(1.0))
