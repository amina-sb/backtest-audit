"""Transaction-cost sensitivity of a strategy.

A backtest that ignores trading costs reports the *gross* edge. Whether that
edge survives depends on how much the strategy trades, so the useful question
is not "what is the Sharpe ratio net of 5 bps?" but "how fast does the Sharpe
ratio fall as costs rise, and where does it reach zero?"

Conventions shared by every function in this module:

* ``positions[t]`` are portfolio weights (fraction of capital per asset)
  chosen at the close of bar ``t``. They earn ``returns[t + 1]``, the same
  alignment as the standard (delay 0) timing in
  :func:`backtest_audit.leakage.signal_delay_profile`.
* Turnover is the traded fraction of capital, ``sum_i |w[t, i] - w[t-1, i]|``,
  counting both legs of a rebalance. Entering the first position counts as a
  trade; the final liquidation does not.
* Costs are **one-way** and expressed in basis points of traded notional,
  i.e. half-spread plus commission plus fees per unit bought *or* sold.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

__all__ = ["turnover"]


def _as_positions(positions: Any) -> NDArray[np.float64]:
    w = np.asarray(positions, dtype=np.float64)
    if w.ndim not in (1, 2):
        raise ValueError(f"positions must be 1-D or 2-D with time on axis 0, got shape {w.shape}")
    if w.shape[0] < 1:
        raise ValueError("positions is empty")
    if np.any(np.isinf(w)):
        raise ValueError("positions contains infinite values")
    return np.where(np.isnan(w), 0.0, w)


def turnover(positions: Any, *, initial: Any = 0.0) -> NDArray[np.float64]:
    """Traded fraction of capital at each bar.

    Parameters
    ----------
    positions:
        Weights per bar, shape ``(T,)`` for one asset or ``(T, N)`` for a
        portfolio (a pandas Series or DataFrame works). NaN means flat.
    initial:
        Holdings before the first bar, scalar or one weight per asset.
        The default ``0`` treats the first position as a trade from cash.

    Returns
    -------
    numpy.ndarray
        Shape ``(T,)``: ``sum_i |w[t, i] - w[t-1, i]|``. A full flip from
        +1 to -1 in one asset is a turnover of 2.
    """
    w = _as_positions(positions)
    w2 = w.reshape(w.shape[0], -1)
    w0 = np.broadcast_to(np.asarray(initial, dtype=np.float64), w2.shape[1:])
    prev = np.vstack([w0[None, :], w2[:-1]])
    return np.abs(w2 - prev).sum(axis=1)
