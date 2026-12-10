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

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

__all__ = ["CostSensitivity", "cost_sensitivity", "turnover"]

BPS = 1e-4
DEFAULT_COSTS_BPS = (0.0, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0)


def _as_positions(positions: Any) -> NDArray[np.float64]:
    w = np.asarray(positions, dtype=np.float64)
    if w.ndim not in (1, 2):
        raise ValueError(f"positions must be 1-D or 2-D with time on axis 0, got shape {w.shape}")
    if w.shape[0] < 1:
        raise ValueError("positions is empty")
    if np.any(np.isinf(w)):
        raise ValueError("positions contains infinite values")
    return np.where(np.isnan(w), 0.0, w)


def _held_returns(w: NDArray[np.float64], returns: Any) -> NDArray[np.float64]:
    """Returns aligned with flat-filled weights ``w``, with unheld NaNs set to 0.

    A NaN return (an asset that is not listed on that bar) is harmless where
    the position carried into the bar, ``w[t - 1]``, is zero: the bar earns
    nothing from that asset. Where a position is held, it is a data gap the
    caller has to resolve, so it is an error rather than a silent zero.
    """
    r = np.asarray(returns, dtype=np.float64)
    if r.shape != w.shape:
        raise ValueError(
            f"positions and returns must have the same shape, got {w.shape} and {r.shape}"
        )
    if np.any(np.isinf(r)):
        raise ValueError("returns contains infinite values")
    missing = np.isnan(r)
    if not missing.any():
        return r
    held = np.zeros(w.shape, dtype=bool)
    held[1:] = w[:-1] != 0.0
    bad = missing & held
    if bad.any():
        loc = np.argwhere(bad)[0]
        where = f"bar {loc[0]}" + (f", asset {loc[1]}" if loc.size > 1 else "")
        raise ValueError(
            f"returns is NaN at {where}, where the strategy holds a position from the previous bar"
        )
    return np.where(missing, 0.0, r)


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


@dataclass(frozen=True)
class _PnlMoments:
    """Sample moments of gross P&L ``g`` and lagged turnover ``u`` (``ddof=1``)."""

    n: int
    mean_g: float
    mean_u: float
    var_g: float
    var_u: float
    cov_gu: float

    def sharpe(self, cost: NDArray[np.float64]) -> NDArray[np.float64]:
        """Exact per-period Sharpe ratio of ``g - cost * u`` for each cost."""
        mean = self.mean_g - cost * self.mean_u
        var = self.var_g - 2.0 * cost * self.cov_gu + cost**2 * self.var_u
        var = np.maximum(var, 0.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(var > 0.0, mean / np.sqrt(var), np.nan)


@dataclass(frozen=True)
class CostSensitivity:
    """Strategy performance as a function of one-way trading cost.

    Attributes
    ----------
    costs_bps:
        One-way costs evaluated, in basis points of traded notional.
    sharpe:
        Per-period Sharpe ratio of net returns at each cost.
    sharpe_annualized:
        The same, annualised with ``periods_per_year``.
    mean_return_annualized:
        Annualised arithmetic mean net return at each cost.
    break_even_bps:
        One-way cost at which the mean net return is exactly zero
        (``inf`` if the strategy never trades, ``0`` if the gross mean is not
        positive).
    mean_turnover:
        Average traded fraction of capital per bar.
    annual_turnover:
        ``mean_turnover * periods_per_year``.
    holding_period:
        Average holding period in bars, ``2 * mean gross exposure / mean
        turnover`` (``inf`` if the strategy never trades).
    n_obs:
        Number of net-return observations.
    periods_per_year:
        Bars per year used for annualisation.
    """

    costs_bps: NDArray[np.float64]
    sharpe: NDArray[np.float64]
    sharpe_annualized: NDArray[np.float64]
    mean_return_annualized: NDArray[np.float64]
    break_even_bps: float
    mean_turnover: float
    annual_turnover: float
    holding_period: float
    n_obs: int
    periods_per_year: float
    _moments: _PnlMoments = field(repr=False, compare=False)

    @property
    def gross_sharpe_annualized(self) -> float:
        """Annualised Sharpe ratio before costs."""
        return self.at(0.0)

    def at(self, cost_bps: float) -> float:
        """Annualised net Sharpe ratio at any one-way cost (exact, not interpolated)."""
        sr = self._moments.sharpe(np.asarray([cost_bps * BPS]))
        return float(sr[0] * math.sqrt(self.periods_per_year))

    def summary(self) -> str:
        """Human-readable table of Sharpe ratio against cost."""
        lines = [
            f"Cost sensitivity over {self.n_obs} periods: annual turnover "
            f"{self.annual_turnover:.1f}x, holding period {self.holding_period:.1f} bars, "
            f"break-even cost {self.break_even_bps:.1f} bps one-way.",
            "  cost (bps)  Sharpe (ann.)  mean return (ann.)",
        ]
        for c, sr, mu in zip(
            self.costs_bps, self.sharpe_annualized, self.mean_return_annualized, strict=True
        ):
            lines.append(f"  {c:10.1f}  {sr:13.2f}  {mu:18.2%}")
        return "\n".join(lines)


def cost_sensitivity(
    positions: Any,
    returns: Any,
    *,
    costs_bps: Sequence[float] = DEFAULT_COSTS_BPS,
    periods_per_year: float = 252.0,
) -> CostSensitivity:
    """Net Sharpe ratio and mean return across a grid of one-way trading costs.

    Net return over bar ``t + 1`` is ``w[t] . r[t + 1] - c * turnover[t]``:
    the cost of the trade that set up ``w[t]`` is charged to the bar the new
    position is held over.

    Parameters
    ----------
    positions:
        Weights decided at the close of each bar, shape ``(T,)`` or ``(T, N)``.
        NaN means flat.
    returns:
        Asset returns per bar with the same shape; ``returns[t]`` is the
        return realised over bar ``t``. NaN (asset not listed) is allowed
        where no position is held into the bar.
    costs_bps:
        One-way costs to evaluate, in basis points of traded notional.
    periods_per_year:
        Bars per year, for annualisation.

    Returns
    -------
    CostSensitivity

    Notes
    -----
    Because a linear cost enters the net return as ``g - c u``, its mean and
    variance are exact quadratics in ``c`` given the sample moments of the
    gross P&L ``g`` and turnover ``u``. The Sharpe ratio at any cost, and the
    break-even cost ``mean(g) / mean(u)``, therefore need one pass over the
    data, not one backtest per cost.
    """
    w = _as_positions(positions)
    r = _held_returns(w, returns)
    if w.shape[0] < 3:
        raise ValueError("need at least 3 bars")
    if periods_per_year <= 0:
        raise ValueError("periods_per_year must be positive")
    grid = np.asarray(costs_bps, dtype=np.float64)
    if grid.ndim != 1 or grid.size == 0 or np.any(grid < 0) or not np.all(np.isfinite(grid)):
        raise ValueError("costs_bps must be a non-empty 1-D sequence of non-negative numbers")

    w2 = w.reshape(w.shape[0], -1)
    gross = (w2[:-1] * r.reshape(r.shape[0], -1)[1:]).sum(axis=1)
    u = turnover(w2)[:-1]
    cov = np.cov(gross, u, ddof=1)
    moments = _PnlMoments(
        n=int(gross.size),
        mean_g=float(gross.mean()),
        mean_u=float(u.mean()),
        var_g=float(cov[0, 0]),
        var_u=float(cov[1, 1]),
        cov_gu=float(cov[0, 1]),
    )

    if moments.mean_u == 0.0:
        break_even = math.inf
    else:
        break_even = max(moments.mean_g, 0.0) / moments.mean_u / BPS
    exposure = float(np.abs(w2[:-1]).sum(axis=1).mean())
    holding = math.inf if moments.mean_u == 0.0 else 2.0 * exposure / moments.mean_u

    cost = grid * BPS
    sharpe = moments.sharpe(cost)
    return CostSensitivity(
        costs_bps=grid,
        sharpe=sharpe,
        sharpe_annualized=sharpe * math.sqrt(periods_per_year),
        mean_return_annualized=(moments.mean_g - cost * moments.mean_u) * periods_per_year,
        break_even_bps=float(break_even),
        mean_turnover=moments.mean_u,
        annual_turnover=moments.mean_u * periods_per_year,
        holding_period=float(holding),
        n_obs=moments.n,
        periods_per_year=float(periods_per_year),
        _moments=moments,
    )
