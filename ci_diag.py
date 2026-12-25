"""Temporary: locate the macOS arm64 step-down max-T difference."""

import numpy as np
from scipy.stats import norm

from backtest_audit import maxt_adjusted_pvalues
from backtest_audit.haircut import _step_down_maxt
from backtest_audit.trials import correlation_factor

np.show_config()
n, rho = 50, 0.9
c = np.full((n, n), rho)
np.fill_diagonal(c, 1.0)
eigval, eigvec = np.linalg.eigh(c)
print("eigval first/last", eigval[:2], eigval[-2:])
print("eigvec orthonormality err", np.max(np.abs(eigvec.T @ eigvec - np.eye(n))))
f = correlation_factor(c)
print("factor", f.shape, "F F^T err", np.max(np.abs(f @ f.T - c)))

g = np.random.default_rng(0).standard_normal((20_000, f.shape[1]))
w_blas = g @ f.T
w_ref = np.einsum("ij,kj->ik", g, f, optimize=False)
print("matmul vs einsum max diff", np.max(np.abs(w_blas - w_ref)))
for name, w in (("blas", w_blas), ("einsum", w_ref)):
    cc = np.corrcoef(w, rowvar=False)
    print(name, "var range", w.var(0).min(), w.var(0).max(), "corr err", np.max(np.abs(cc - c)))


def stepdown(t, draw_fn, seed):
    stat = np.abs(t)
    p = 2 * norm.sf(stat)
    plain_rng, tail_rng = np.random.default_rng(seed).spawn(2)

    def draw(rng):
        return draw_fn(rng.standard_normal((20_000, f.shape[1])))

    z = np.abs(draw(plain_rng))
    return _step_down_maxt(stat, p, z, draw, tail_rng, f, two_sided=True)[1]


for c2 in (2.0, 3.0):
    t = np.zeros(n)
    t[0], t[1] = 6.0, c2
    lib = [maxt_adjusted_pvalues(t, c, step_down=True, n_draws=20_000, seed=s)[1] for s in range(5)]
    blas = [stepdown(t, lambda x: x @ f.T, s) for s in range(5)]
    ein = [stepdown(t, lambda x: np.einsum("ij,kj->ik", x, f, optimize=False), s) for s in range(5)]
    sub = np.zeros(n - 1)
    sub[0] = c2
    single = [
        maxt_adjusted_pvalues(sub, c[1:, 1:], n_draws=20_000, seed=s)[0] for s in range(5)
    ]
    print(f"c2={c2} library  ", np.round(lib, 5))
    print(f"c2={c2} blas draw", np.round(blas, 5))
    print(f"c2={c2} einsum   ", np.round(ein, 5))
    print(f"c2={c2} single 49", np.round(single, 5))

print("eigvec[:3, :3]", eigvec[:3, :3])
from backtest_audit.haircut import _tail_by_importance  # noqa: E402

fsub = correlation_factor(c[1:, 1:])
for c2 in (2.0, 3.0):
    for label, mult in (("blas", lambda x, m: x @ m.T),
                        ("einsum", lambda x, m: np.einsum("ij,kj->ik", x, m, optimize=False))):
        res = {"sub50": [], "own49": [], "all50": []}
        for s in range(40):
            rng = np.random.default_rng(s)
            w = mult(rng.standard_normal((20_000, n)), f)
            res["sub50"].append(_tail_by_importance(c2, np.arange(1, n), w, f @ f.T, rng, two_sided=True))
            rng = np.random.default_rng(s)
            w = mult(rng.standard_normal((20_000, n - 1)), fsub)
            res["own49"].append(_tail_by_importance(c2, np.arange(n - 1), w, fsub @ fsub.T, rng, two_sided=True))
            rng = np.random.default_rng(s)
            w = mult(rng.standard_normal((20_000, n)), f)
            res["all50"].append(_tail_by_importance(c2, np.arange(n), w, f @ f.T, rng, two_sided=True))
        print(c2, label, {k: (round(float(np.mean(v)), 5), round(float(np.std(v)), 5)) for k, v in res.items()})
