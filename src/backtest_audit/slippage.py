"""Size-dependent trading costs and strategy capacity.

:func:`backtest_audit.costs.cost_sensitivity` charges a fixed cost per unit
traded. That is right for commissions and for small orders that only cross the
spread, but a large order moves the price against itself. Empirically the
average impact of a metaorder of ``Q`` shares grows like the square root of
its size relative to market volume ``V`` (Almgren et al. 2005; Toth et al.
2011)::

    impact = Y * sigma * (Q / V) ** 0.5

where ``sigma`` is the asset's volatility over the same horizon as ``V`` and
``Y`` is a constant of order one. Because impact per unit traded grows with
the amount traded, net performance depends on the capital deployed, and every
strategy has a capacity beyond which its edge is consumed by its own trading.

Timing, turnover and units follow :mod:`backtest_audit.costs`: weights
``w[t]`` are set at the close of bar ``t`` and earn ``returns[t + 1]``, the
cost of the trade made at ``t`` is charged to bar ``t + 1``, and every cost is
one-way, as a fraction of traded notional.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from backtest_audit.costs import BPS, _as_positions

__all__ = ["SlippageModel"]


def _broadcast(
    name: str, value: Any, shape: tuple[int, int], single_asset: bool
) -> NDArray[np.float64]:
    """Broadcast a scalar, per-asset ``(N,)``, per-bar or ``(T, N)`` parameter."""
    arr = np.asarray(value, dtype=np.float64)
    if single_asset and arr.ndim == 1 and arr.shape[0] == shape[0]:
        arr = arr[:, None]
    try:
        return np.broadcast_to(arr, shape)
    except ValueError:
        raise ValueError(
            f"{name} with shape {arr.shape} does not broadcast to positions {shape}"
        ) from None


def _check_where_traded(name: str, values: NDArray[np.float64], traded: NDArray[np.bool_]) -> None:
    bad = traded & ~(np.isfinite(values) & (values > 0))
    if np.any(bad):
        t, i = np.argwhere(bad)[0]
        raise ValueError(
            f"{name} must be positive and finite wherever the strategy trades "
            f"(first offending bar {t}, asset {i})"
        )


@dataclass(frozen=True, eq=False)
class SlippageModel:
    """One-way trading cost as a function of trade size.

    For a trade that changes the weight of an asset by ``dw`` at capital ``K``,
    the cost per unit of traded notional is::

        fixed_bps * 1e-4 + spread / 2
            + impact_coef * volatility * (K * |dw| / dollar_volume) ** impact_exponent

    The first two terms are linear in the amount traded; the last is the
    market-impact term and makes the cost depend on capital.

    Parameters
    ----------
    fixed_bps:
        Commission and fees, in basis points of traded notional.
    spread:
        Quoted bid-ask spread as a fraction of price (``0.0004`` is 4 bps). A
        marketable order pays half of it. Scalar, per asset ``(N,)``, per bar
        ``(T,)`` for a single asset, or ``(T, N)``.
    volatility:
        Return volatility per bar (daily volatility for daily bars), same
        shapes as ``spread``. Needed for market impact.
    dollar_volume:
        Traded value per bar, in the same currency as the capital, same shapes
        as ``spread``. Needed for market impact.
    impact_coef:
        ``Y`` in the impact formula. Estimates for liquid equities are mostly
        between 0.5 and 1; the default 1 is conservative.
    impact_exponent:
        ``0.5`` is the square-root law; ``1`` gives linear impact (Kyle
        lambda), which is more punitive for large trades.
    """

    fixed_bps: float = 0.0
    spread: Any = 0.0
    volatility: Any = None
    dollar_volume: Any = None
    impact_coef: float = 1.0
    impact_exponent: float = 0.5

    def __post_init__(self) -> None:
        if not (math.isfinite(self.fixed_bps) and self.fixed_bps >= 0):
            raise ValueError("fixed_bps must be a non-negative number")
        if (self.volatility is None) != (self.dollar_volume is None):
            raise ValueError("market impact needs both volatility and dollar_volume")
        if not (math.isfinite(self.impact_coef) and self.impact_coef >= 0):
            raise ValueError("impact_coef must be a non-negative number")
        if not (0 < self.impact_exponent <= 1):
            raise ValueError("impact_exponent must be in (0, 1]")
        spread = np.asarray(self.spread, dtype=np.float64)
        if np.any(spread < 0) or np.any(np.isinf(spread)):
            raise ValueError("spread must be non-negative and finite")

    @property
    def has_impact(self) -> bool:
        """Whether the model includes a size-dependent impact term."""
        return self.volatility is not None and self.impact_coef > 0

    def _trades(
        self, positions: Any, initial: Any
    ) -> tuple[NDArray[np.float64], tuple[int, int], bool]:
        w = _as_positions(positions)
        single = w.ndim == 1
        w2 = w.reshape(w.shape[0], -1)
        w0 = np.broadcast_to(np.asarray(initial, dtype=np.float64), w2.shape[1:])
        dw = np.abs(np.diff(np.vstack([w0[None, :], w2]), axis=0))
        return dw, (w2.shape[0], w2.shape[1]), single

    def _components(
        self, positions: Any, initial: Any = 0.0
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Per-bar cost split as ``linear[t] + K ** impact_exponent * impact[t]``."""
        dw, shape, single = self._trades(positions, initial)
        traded = dw > 0
        spread = _broadcast("spread", self.spread, shape, single)
        if np.any(np.isnan(spread[traded])):
            raise ValueError("spread is NaN on a bar where the strategy trades")
        linear = (dw * (self.fixed_bps * BPS + 0.5 * spread)).sum(axis=1)

        impact = np.zeros(shape[0])
        if self.has_impact:
            vol = _broadcast("volatility", self.volatility, shape, single)
            adv = _broadcast("dollar_volume", self.dollar_volume, shape, single)
            _check_where_traded("volatility", vol, traded)
            _check_where_traded("dollar_volume", adv, traded)
            beta = self.impact_exponent
            with np.errstate(divide="ignore", invalid="ignore"):
                per_asset = self.impact_coef * vol * dw ** (1.0 + beta) / adv**beta
            impact = np.where(traded, per_asset, 0.0).sum(axis=1)
        return linear, impact

    def cost(
        self, positions: Any, capital: float = 1.0, *, initial: Any = 0.0
    ) -> NDArray[np.float64]:
        """Cost of each bar's rebalance as a fraction of capital, shape ``(T,)``.

        ``cost[t]`` is the cost of trading from ``w[t - 1]`` to ``w[t]`` at the
        close of bar ``t`` (from ``initial`` for ``t = 0``).
        """
        if not (math.isfinite(capital) and capital > 0):
            raise ValueError("capital must be a positive number")
        linear, impact = self._components(positions, initial)
        return linear + capital**self.impact_exponent * impact

    def participation(
        self, positions: Any, capital: float, *, initial: Any = 0.0
    ) -> NDArray[np.float64]:
        """Traded value over bar volume, ``K * |dw| / dollar_volume``, shape ``(T, N)``.

        Participation above roughly 10% of volume is hard to execute within
        one bar, and the impact formula is not calibrated there.
        """
        if self.dollar_volume is None:
            raise ValueError("participation needs dollar_volume")
        if not (math.isfinite(capital) and capital > 0):
            raise ValueError("capital must be a positive number")
        dw, shape, single = self._trades(positions, initial)
        adv = _broadcast("dollar_volume", self.dollar_volume, shape, single)
        _check_where_traded("dollar_volume", adv, dw > 0)
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(dw > 0, capital * dw / adv, 0.0)
