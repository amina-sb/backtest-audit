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

By default the impact of a trade is gone by the next bar. With
``impact_half_life`` it decays exponentially instead (Obizhaeva & Wang 2013),
and with ``impact_decay_exponent`` as a power law of the lag (Bouchaud et al.
2004; Gatheral 2010), so a trade in the direction of the previous bars' trades
pays for the impact they left behind, and one against them recovers part of
it.

Timing, turnover and units follow :mod:`backtest_audit.costs`: weights
``w[t]`` are set at the close of bar ``t`` and earn ``returns[t + 1]``, the
cost of the trade made at ``t`` is charged to bar ``t + 1``, and every cost is
one-way, as a fraction of traded notional.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.signal import fftconvolve, lfilter

from backtest_audit.costs import BPS, _as_positions, _held_returns, _PnlMoments

__all__ = [
    "CapacityCurve",
    "CapacityUncertainty",
    "ImpactSensitivity",
    "SlippageModel",
    "capacity_curve",
    "capacity_uncertainty",
]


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
    impact_half_life:
        ``None`` (the default): the impact of a trade is gone by the next bar.
        A number of bars ``h``: the price displacement a trade leaves,
        ``sign(dw) * impact_coef * volatility * (K * |dw| / dollar_volume) **
        impact_exponent``, decays by half every ``h`` bars, and every later
        trade in the asset is executed against what is left of it. A buy
        after buys pays more, a sell after buys recovers part of it.
    impact_decay_exponent:
        ``None`` (the default) or ``gamma > 0``: the same displacement, but
        ``(1 + lag) ** -gamma`` of it is left ``lag`` bars later, a power-law
        propagator with a long tail. With concave impact, Gatheral (2010)
        shows the model is free of price manipulation only if ``gamma >=
        1 - impact_exponent``. Not combined with ``impact_half_life``.
    """

    fixed_bps: float = 0.0
    spread: Any = 0.0
    volatility: Any = None
    dollar_volume: Any = None
    impact_coef: float = 1.0
    impact_exponent: float = 0.5
    impact_half_life: float | None = None
    impact_decay_exponent: float | None = None

    def __post_init__(self) -> None:
        if not (math.isfinite(self.fixed_bps) and self.fixed_bps >= 0):
            raise ValueError("fixed_bps must be a non-negative number")
        if (self.volatility is None) != (self.dollar_volume is None):
            raise ValueError("market impact needs both volatility and dollar_volume")
        if not (math.isfinite(self.impact_coef) and self.impact_coef >= 0):
            raise ValueError("impact_coef must be a non-negative number")
        if not (0 < self.impact_exponent <= 1):
            raise ValueError("impact_exponent must be in (0, 1]")
        h = self.impact_half_life
        if h is not None and not (math.isfinite(h) and h > 0):
            raise ValueError("impact_half_life must be a positive number of bars, or None")
        g = self.impact_decay_exponent
        if g is not None:
            if not (math.isfinite(g) and g > 0):
                raise ValueError("impact_decay_exponent must be a positive number, or None")
            if h is not None:
                raise ValueError("give impact_half_life or impact_decay_exponent, not both")
        spread = np.asarray(self.spread, dtype=np.float64)
        if np.any(spread < 0) or np.any(np.isinf(spread)):
            raise ValueError("spread must be non-negative and finite")

    @property
    def has_impact(self) -> bool:
        """Whether the model includes a size-dependent impact term."""
        return self.volatility is not None and self.impact_coef > 0

    @property
    def decay(self) -> float:
        """Share of a trade's impact left one bar later: ``2 ** (-1 / impact_half_life)``."""
        if self.impact_half_life is None:
            return 0.0
        return float(2.0 ** (-1.0 / self.impact_half_life))

    def _trades(
        self, positions: Any, initial: Any
    ) -> tuple[NDArray[np.float64], tuple[int, int], bool]:
        """Signed weight changes, shape ``(T, N)``."""
        w = _as_positions(positions)
        single = w.ndim == 1
        w2 = w.reshape(w.shape[0], -1)
        w0 = np.broadcast_to(np.asarray(initial, dtype=np.float64), w2.shape[1:])
        dw = np.diff(np.vstack([w0[None, :], w2]), axis=0)
        return dw, (w2.shape[0], w2.shape[1]), single

    def _components(
        self, positions: Any, initial: Any = 0.0
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Per-bar cost split as ``linear[t] + K ** impact_exponent * impact[t]``."""
        linear, impact = self._asset_components(positions, initial)
        return linear, impact.sum(axis=1)

    def _asset_components(
        self, positions: Any, initial: Any = 0.0
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Like :meth:`_components`, with the impact part per asset, shape ``(T, N)``.

        Column ``i`` depends only on asset ``i``'s trades and market data, also
        with decay: the left-over displacement is filtered asset by asset.
        """
        signed, shape, single = self._trades(positions, initial)
        dw = np.abs(signed)
        traded = dw > 0
        spread = _broadcast("spread", self.spread, shape, single)
        if np.any(np.isnan(spread[traded])):
            raise ValueError("spread is NaN on a bar where the strategy trades")
        linear = (dw * (self.fixed_bps * BPS + 0.5 * spread)).sum(axis=1)

        impact = np.zeros(shape)
        if self.has_impact:
            vol = _broadcast("volatility", self.volatility, shape, single)
            adv = _broadcast("dollar_volume", self.dollar_volume, shape, single)
            _check_where_traded("volatility", vol, traded)
            _check_where_traded("dollar_volume", adv, traded)
            beta = self.impact_exponent
            with np.errstate(divide="ignore", invalid="ignore"):
                # price displacement of each trade per unit of K ** beta
                shift = np.where(traded, self.impact_coef * vol * (dw / adv) ** beta, 0.0)
            per_asset = dw * shift
            left = self._left(np.sign(signed) * shift)
            if left is not None:
                per_asset = per_asset + signed * left
            impact = per_asset
        return linear, impact

    def _left(self, shift: NDArray[np.float64]) -> NDArray[np.float64] | None:
        """Displacement left at each bar by every earlier trade, or ``None`` if none is."""
        rho = self.decay
        if rho > 0:
            # left[t] = rho * (left[t - 1] + shift[t - 1])
            return np.asarray(lfilter([0.0, rho], [1.0, -rho], shift, axis=0))
        gamma = self.impact_decay_exponent
        if gamma is None or shift.shape[0] < 2:
            return None
        # left[t] = sum over s < t of (1 + t - s) ** -gamma * shift[s]: no
        # recursion, so convolve along time by FFT in O(T log T) per asset
        n = shift.shape[0]
        kernel = np.zeros(n)
        kernel[1:] = (1.0 + np.arange(1, n)) ** -gamma
        return np.asarray(fftconvolve(shift, kernel[:, None], axes=0)[:n])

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
        signed, shape, single = self._trades(positions, initial)
        dw = np.abs(signed)
        adv = _broadcast("dollar_volume", self.dollar_volume, shape, single)
        _check_where_traded("dollar_volume", adv, dw > 0)
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(dw > 0, capital * dw / adv, 0.0)


@dataclass(frozen=True)
class ImpactSensitivity:
    """Capacity of one strategy across values of the impact coefficient ``Y``.

    Attributes
    ----------
    impact_coefs:
        The coefficients evaluated, ascending.
    break_even_capital, profit_maximizing_capital:
        Both capacities at each coefficient (see :class:`CapacityCurve`).
    capacity:
        Capital at which the annualised net Sharpe ratio falls to
        ``target_sharpe``, at each coefficient; NaN without a target.
    sharpe_annualized:
        Annualised net Sharpe ratio at ``capital``, at each coefficient; NaN
        without a capital.
    capital, target_sharpe:
        The inputs, or ``None``.
    impact_exponent:
        ``beta`` of the model; every capacity scales like ``Y ** (-1 / beta)``.
    """

    impact_coefs: NDArray[np.float64]
    break_even_capital: NDArray[np.float64]
    profit_maximizing_capital: NDArray[np.float64]
    capacity: NDArray[np.float64]
    sharpe_annualized: NDArray[np.float64]
    capital: float | None
    target_sharpe: float | None
    impact_exponent: float

    def summary(self) -> str:
        """Human-readable table, one row per coefficient."""
        columns = [
            ("break-even", self.break_even_capital, ",.0f"),
            ("P&L-maximising", self.profit_maximizing_capital, ",.0f"),
        ]
        if self.target_sharpe is not None:
            columns.append((f"capacity at SR {self.target_sharpe:.2f}", self.capacity, ",.0f"))
        if self.capital is not None:
            columns.append((f"Sharpe at {self.capital:,.0f}", self.sharpe_annualized, ".2f"))
        widths = [max(len(name), 14) for name, _, _ in columns]
        lines = [
            "Capacity against the impact coefficient Y (capacities scale like "
            f"Y ** -{1.0 / self.impact_exponent:g}):",
            "      Y"
            + "".join(f"  {name:>{w}}" for (name, _, _), w in zip(columns, widths, strict=True)),
        ]
        for i, y in enumerate(self.impact_coefs):
            cells = "".join(
                f"  {values[i]:>{w}{fmt}}"
                for (_, values, fmt), w in zip(columns, widths, strict=True)
            )
            lines.append(f"  {y:5.2f}{cells}")
        return "\n".join(lines)


@dataclass(frozen=True)
class CapacityCurve:
    """Net performance of a strategy as a function of capital deployed.

    Attributes
    ----------
    capitals:
        Capital levels evaluated.
    sharpe:
        Per-period net Sharpe ratio at each capital.
    sharpe_annualized:
        The same, annualised.
    mean_return_annualized:
        Annualised mean net return at each capital.
    cost_annualized:
        Annualised average trading cost (all components) at each capital.
    max_participation:
        Largest single-bar participation rate at each capital (NaN without
        ``dollar_volume``).
    gross_sharpe_annualized:
        Annualised Sharpe ratio before any trading cost.
    break_even_capital:
        Capital at which the mean net return reaches zero. ``inf`` if the
        model has no impact term and the strategy is profitable after its
        linear costs; ``0`` if it is not.
    n_obs:
        Number of net-return observations.
    periods_per_year:
        Bars per year used for annualisation.
    impact_exponent:
        ``beta`` of the model the curve was computed with.
    impact_coef:
        ``Y`` of the model the curve was computed with; ``0`` if the model has
        no impact term.
    impact_half_life:
        Half-life in bars of the model's impact, ``None`` if impact is gone by
        the next bar or the model has no impact term.
    impact_decay_exponent:
        ``gamma`` of the model's power-law propagator, ``None`` without one.
    """

    capitals: NDArray[np.float64]
    sharpe: NDArray[np.float64]
    sharpe_annualized: NDArray[np.float64]
    mean_return_annualized: NDArray[np.float64]
    cost_annualized: NDArray[np.float64]
    max_participation: NDArray[np.float64]
    gross_sharpe_annualized: float
    break_even_capital: float
    n_obs: int
    periods_per_year: float
    impact_exponent: float
    impact_coef: float
    impact_half_life: float | None
    impact_decay_exponent: float | None
    _moments: _PnlMoments = field(repr=False, compare=False)
    _linear_cost: float = field(repr=False, compare=False)

    @property
    def profit_maximizing_capital(self) -> float:
        """Capital that maximises expected net P&L in currency, ``K * mean(net return)``.

        P&L ``K * (m - K ** beta * b)`` peaks at
        ``break_even_capital * (1 + beta) ** (-1 / beta)``: 44% of break-even
        under the square-root law, 50% under linear impact.
        """
        beta = self.impact_exponent
        return self.break_even_capital * (1.0 + beta) ** (-1.0 / beta)

    def at(self, capital: float) -> float:
        """Annualised net Sharpe ratio at any capital (exact, not interpolated)."""
        s = np.asarray([capital**self.impact_exponent])
        return float(self._moments.sharpe(s)[0] * math.sqrt(self.periods_per_year))

    def capacity(self, target_sharpe: float) -> float:
        """Smallest capital at which the annualised net Sharpe ratio falls to ``target_sharpe``.

        Returns ``0`` if the strategy is below the target even at negligible
        size, and ``inf`` if it never falls to the target.
        """
        if not math.isfinite(target_sharpe):
            raise ValueError("target_sharpe must be finite")
        m = self._moments
        theta = target_sharpe / math.sqrt(self.periods_per_year)
        sr0 = float(m.sharpe(np.zeros(1))[0])
        if not sr0 > theta:
            return 0.0
        if theta == 0.0:
            # The quadratic below has a double root here, which round-off can
            # turn into a complex pair; the answer is where the mean hits zero.
            return self.break_even_capital
        # SR(s) = theta with s = K ** beta. Squaring gives a quadratic in s;
        # roots where the sign of the mean disagrees with theta are spurious.
        a = m.mean_u**2 - theta**2 * m.var_u
        b = -2.0 * (m.mean_g * m.mean_u - theta**2 * m.cov_gu)
        c = m.mean_g**2 - theta**2 * m.var_g
        roots = np.roots([a, b, c])
        real = roots[np.abs(roots.imag) <= 1e-9 * np.abs(roots.real)].real
        candidates = np.sort(real[real > 0])
        if candidates.size:
            sr = m.sharpe(candidates)
            ok = np.isclose(sr, theta, rtol=1e-6, atol=1e-9 * max(abs(sr0), abs(theta)))
            if np.any(ok):
                return float(candidates[ok][0] ** (1.0 / self.impact_exponent))
        return math.inf

    def with_impact_coef(self, impact_coef: float) -> CapacityCurve:
        """The same curve under a different impact coefficient ``Y``, without re-running.

        Impact cost is ``Y * K ** beta * b[t]``, so scaling ``Y`` by ``c`` scales
        the impact moments by ``c`` (mean, covariance with P&L) and ``c ** 2``
        (variance) and leaves everything else unchanged. Every capacity moves by
        the factor ``(Y / impact_coef) ** (1 / beta)``: under the square-root
        law, half the coefficient means four times the capacity.
        """
        if not (math.isfinite(impact_coef) and impact_coef > 0):
            raise ValueError("impact_coef must be a positive number")
        if self.impact_coef == 0:
            raise ValueError("the curve was computed without an impact term")
        c = impact_coef / self.impact_coef
        m = self._moments
        moments = replace(m, mean_u=c * m.mean_u, var_u=c * c * m.var_u, cov_gu=c * m.cov_gu)
        return _curve_from_moments(
            capitals=self.capitals,
            moments=moments,
            linear_cost=self._linear_cost,
            max_participation=self.max_participation,
            gross_sharpe_annualized=self.gross_sharpe_annualized,
            periods_per_year=self.periods_per_year,
            impact_exponent=self.impact_exponent,
            impact_coef=float(impact_coef),
            impact_half_life=self.impact_half_life,
            impact_decay_exponent=self.impact_decay_exponent,
        )

    def impact_sensitivity(
        self,
        impact_coefs: Sequence[float] = (0.5, 0.75, 1.0, 1.25, 1.5),
        *,
        capital: float | None = None,
        target_sharpe: float | None = None,
    ) -> ImpactSensitivity:
        """Capacities and the net Sharpe ratio at ``capital`` across impact coefficients.

        The default range, 0.5 to 1.5, covers most published estimates of
        ``Y`` for liquid equities (see docs/design.md, section 8). Each row is
        exact (:meth:`with_impact_coef`).
        """
        coefs = np.sort(np.asarray(impact_coefs, dtype=np.float64))
        if coefs.ndim != 1 or coefs.size == 0 or not np.all(np.isfinite(coefs) & (coefs > 0)):
            raise ValueError("impact_coefs must be a non-empty 1-D sequence of positive numbers")
        if capital is not None and not (math.isfinite(capital) and capital > 0):
            raise ValueError("capital must be a positive number")
        curves = [self.with_impact_coef(float(y)) for y in coefs]
        nan = np.full(coefs.shape, np.nan)
        return ImpactSensitivity(
            impact_coefs=coefs,
            break_even_capital=np.array([c.break_even_capital for c in curves]),
            profit_maximizing_capital=np.array([c.profit_maximizing_capital for c in curves]),
            capacity=nan
            if target_sharpe is None
            else np.array([c.capacity(target_sharpe) for c in curves]),
            sharpe_annualized=nan if capital is None else np.array([c.at(capital) for c in curves]),
            capital=None if capital is None else float(capital),
            target_sharpe=None if target_sharpe is None else float(target_sharpe),
            impact_exponent=self.impact_exponent,
        )

    @property
    def impact_model(self) -> str:
        """One-line description of the impact model, e.g. for report assumptions."""
        if self.impact_coef == 0:
            return "no market impact"
        beta = self.impact_exponent
        law = {0.5: "square-root", 1.0: "linear"}.get(beta, f"power {beta:g}")
        if self.impact_half_life is not None:
            decay = f"half-life {self.impact_half_life:g} bars"
        elif self.impact_decay_exponent is not None:
            decay = f"decaying like (1 + lag) ** -{self.impact_decay_exponent:g}"
        else:
            decay = "gone by the next bar"
        return f"{law} impact, Y = {self.impact_coef:g}, {decay}"

    def to_dict(self) -> dict[str, Any]:
        """JSON-friendly dictionary of the grid, both capacities and the impact model.

        Infinite capacities stay ``inf`` here; :meth:`AuditReport.to_dict
        <backtest_audit.report.AuditReport.to_dict>` writes them as ``None``.
        """
        return {
            "capitals": self.capitals.tolist(),
            "sharpe_annualized": self.sharpe_annualized.tolist(),
            "mean_return_annualized": self.mean_return_annualized.tolist(),
            "cost_annualized": self.cost_annualized.tolist(),
            "max_participation": self.max_participation.tolist(),
            "gross_sharpe_annualized": self.gross_sharpe_annualized,
            "break_even_capital": self.break_even_capital,
            "profit_maximizing_capital": self.profit_maximizing_capital,
            "n_obs": self.n_obs,
            "periods_per_year": self.periods_per_year,
            "impact_coef": self.impact_coef,
            "impact_exponent": self.impact_exponent,
            "impact_half_life": self.impact_half_life,
            "impact_decay_exponent": self.impact_decay_exponent,
        }

    def summary(self) -> str:
        """Human-readable table of net performance against capital."""
        lines = [
            f"Capacity over {self.n_obs} periods: gross Sharpe {self.gross_sharpe_annualized:.2f}, "
            f"break-even capital {self.break_even_capital:,.0f}, "
            f"P&L-maximising capital {self.profit_maximizing_capital:,.0f}.",
            f"Impact model: {self.impact_model}.",
            "         capital  Sharpe (ann.)  mean return (ann.)  cost (ann.)  max participation",
        ]
        for k, sr, mu, cost, part in zip(
            self.capitals,
            self.sharpe_annualized,
            self.mean_return_annualized,
            self.cost_annualized,
            self.max_participation,
            strict=True,
        ):
            part_s = "n/a" if math.isnan(part) else f"{part:.2%}"
            lines.append(f"  {k:14,.0f}  {sr:13.2f}  {mu:18.2%}  {cost:11.2%}  {part_s:>17}")
        return "\n".join(lines)


@dataclass(frozen=True)
class CapacityUncertainty:
    """Capacity of one strategy under random per-asset errors in ``sigma`` and ``V``.

    Each draw multiplies every asset's ``volatility`` by ``e_i`` and its
    ``dollar_volume`` by ``f_i``, independent lognormal factors with mean one,
    and evaluates the capacities exactly (see :func:`capacity_uncertainty`).

    Attributes
    ----------
    break_even_capital, profit_maximizing_capital:
        Both capacities in each draw, shape ``(n_draws,)``.
    capacity:
        Capital at which the annualised net Sharpe ratio falls to
        ``target_sharpe``, in each draw; NaN without a target.
    sharpe_annualized:
        Annualised net Sharpe ratio at ``capital`` in each draw; NaN without a
        capital.
    nominal_break_even_capital, nominal_capacity, nominal_sharpe_annualized:
        The same numbers with the model's own ``sigma`` and ``V``.
    volatility_scale, volume_scale:
        The factors ``e`` and ``f``, shape ``(n_draws, N)``.
    volatility_error, volume_error:
        Standard deviations of ``log(e)`` and ``log(f)``.
    effective_assets:
        ``(sum_i m_i) ** 2 / sum_i m_i ** 2`` for the mean impact cost ``m_i``
        of each asset: the number of equally costly assets the impact is
        spread over. NaN if the mean impact is not positive.
    capital, target_sharpe:
        The inputs, or ``None``.
    impact_exponent:
        ``beta`` of the model.
    """

    break_even_capital: NDArray[np.float64]
    profit_maximizing_capital: NDArray[np.float64]
    capacity: NDArray[np.float64]
    sharpe_annualized: NDArray[np.float64]
    nominal_break_even_capital: float
    nominal_capacity: float
    nominal_sharpe_annualized: float
    volatility_scale: NDArray[np.float64]
    volume_scale: NDArray[np.float64]
    volatility_error: float
    volume_error: float
    effective_assets: float
    capital: float | None
    target_sharpe: float | None
    impact_exponent: float

    @property
    def impact_scale(self) -> NDArray[np.float64]:
        """Factor on each asset's impact cost, ``e * f ** -beta``, shape ``(n_draws, N)``."""
        return self.volatility_scale * self.volume_scale**-self.impact_exponent

    def break_even_approximation(self) -> tuple[float, float]:
        """Large-universe approximation: median break-even capital and sd of its log.

        With many assets the impact factor averages to ``E[c] = exp(beta (1 +
        beta) s_V ** 2 / 2)`` (volatility errors average out, volume errors do
        not), which moves the median break-even capital by ``E[c] ** (-1 /
        beta)``; the relative spread of the average is ``sqrt((exp(s ** 2) -
        1) / effective_assets)`` with ``s ** 2 = s_sigma ** 2 + beta ** 2 *
        s_V ** 2``, and the log break-even capital spreads ``1 / beta`` times
        that (docs/design.md, section 8).
        """
        beta = self.impact_exponent
        center = self.nominal_break_even_capital * math.exp(
            -0.5 * (1.0 + beta) * self.volume_error**2
        )
        s2 = self.volatility_error**2 + beta**2 * self.volume_error**2
        log_sd = math.sqrt(math.expm1(s2) / self.effective_assets) / beta
        return center, log_sd

    def interval(self, level: float = 0.9) -> dict[str, tuple[float, float]]:
        """Central interval of each reported quantity across draws.

        Uses the empirical quantiles without interpolation, so infinite
        break-even capitals (impact that pays on average) stay meaningful.
        """
        if not 0 < level < 1:
            raise ValueError("level must be in (0, 1)")
        q = [(1.0 - level) / 2.0, (1.0 + level) / 2.0]
        out = {}
        for name in ("break_even_capital", "profit_maximizing_capital"):
            lo, hi = np.quantile(getattr(self, name), q, method="inverted_cdf")
            out[name] = (float(lo), float(hi))
        if self.target_sharpe is not None:
            lo, hi = np.quantile(self.capacity, q, method="inverted_cdf")
            out["capacity"] = (float(lo), float(hi))
        if self.capital is not None:
            lo, hi = np.quantile(self.sharpe_annualized, q, method="inverted_cdf")
            out["sharpe_annualized"] = (float(lo), float(hi))
        return out

    def to_dict(self, level: float = 0.9) -> dict[str, Any]:
        """JSON-friendly summary: the error model, nominal values, medians and intervals.

        The draws themselves are left out; infinite capacities stay ``inf``.
        """
        intervals = self.interval(level)
        out: dict[str, Any] = {
            "volatility_error": self.volatility_error,
            "volume_error": self.volume_error,
            "n_draws": int(self.break_even_capital.size),
            "effective_assets": self.effective_assets,
            "level": level,
            "capital": self.capital,
            "target_sharpe": self.target_sharpe,
        }
        nominal = {
            "break_even_capital": self.nominal_break_even_capital,
            "profit_maximizing_capital": self.nominal_break_even_capital
            * (1.0 + self.impact_exponent) ** (-1.0 / self.impact_exponent),
            "capacity": self.nominal_capacity,
            "sharpe_annualized": self.nominal_sharpe_annualized,
        }
        for key, (lo, hi) in intervals.items():
            median = float(np.quantile(getattr(self, key), 0.5, method="inverted_cdf"))
            out[key] = {"nominal": nominal[key], "median": median, "lower": lo, "upper": hi}
        return out

    def summary(self, level: float = 0.9) -> str:
        """Human-readable table: nominal value, median and central interval."""
        rows = [
            (
                "break-even capital",
                self.nominal_break_even_capital,
                self.break_even_capital,
                ",.0f",
            ),
            (
                "P&L-maximising capital",
                self.nominal_break_even_capital
                * (1.0 + self.impact_exponent) ** (-1.0 / self.impact_exponent),
                self.profit_maximizing_capital,
                ",.0f",
            ),
        ]
        if self.target_sharpe is not None:
            name = f"capacity at SR {self.target_sharpe:.2f}"
            rows.append((name, self.nominal_capacity, self.capacity, ",.0f"))
        if self.capital is not None:
            name = f"Sharpe at {self.capital:,.0f}"
            rows.append((name, self.nominal_sharpe_annualized, self.sharpe_annualized, ".2f"))
        intervals = self.interval(level)
        keys = ["break_even_capital", "profit_maximizing_capital", "capacity", "sharpe_annualized"]
        keys = [k for k in keys if k in intervals]
        pct = f"{level:.0%}"
        lines = [
            f"Capacity under per-asset errors, {self.break_even_capital.size} draws "
            f"(log sd {self.volatility_error:g} on volatility, {self.volume_error:g} on volume).",
            f"Impact cost spread over {self.effective_assets:.1f} effective assets.",
            f"  {'':<24}  {'nominal':>14}  {'median':>14}  {pct + ' interval':>31}",
        ]
        for (name, nominal, draws, fmt), key in zip(rows, keys, strict=True):
            lo, hi = intervals[key]
            median = float(np.quantile(draws, 0.5, method="inverted_cdf"))
            lines.append(
                f"  {name:<24}  {nominal:>14{fmt}}  {median:>14{fmt}}  "
                f"{lo:>14{fmt}} - {hi:>14{fmt}}"
            )
        return "\n".join(lines)


def capacity_curve(
    positions: Any,
    returns: Any,
    model: SlippageModel,
    *,
    capitals: Sequence[float],
    periods_per_year: float = 252.0,
) -> CapacityCurve:
    """Net Sharpe ratio, mean return and cost across levels of capital.

    Parameters
    ----------
    positions:
        Weights decided at the close of each bar, shape ``(T,)`` or ``(T, N)``.
        NaN means flat.
    returns:
        Asset returns per bar with the same shape. NaN (asset not listed) is
        allowed where no position is held into the bar.
    model:
        The trading-cost model, including the market data it needs.
    capitals:
        Capital levels to evaluate, in the currency of ``model.dollar_volume``.
    periods_per_year:
        Bars per year, for annualisation.

    Returns
    -------
    CapacityCurve

    Notes
    -----
    The per-bar cost is ``a[t] + s * b[t]`` with ``s = K ** impact_exponent``,
    so the net return ``g - a - s b`` is linear in ``s``. As in
    :func:`~backtest_audit.costs.cost_sensitivity`, its mean and variance are
    exact quadratics in ``s``, which gives the Sharpe ratio at any capital and
    the break-even capital ``(mean(g - a) / mean(b)) ** (1 / impact_exponent)``
    in closed form.
    """
    w = _as_positions(positions)
    r = _held_returns(w, returns)
    if w.shape[0] < 3:
        raise ValueError("need at least 3 bars")
    if periods_per_year <= 0:
        raise ValueError("periods_per_year must be positive")
    grid = np.asarray(capitals, dtype=np.float64)
    if grid.ndim != 1 or grid.size == 0 or not np.all(np.isfinite(grid) & (grid > 0)):
        raise ValueError("capitals must be a non-empty 1-D sequence of positive numbers")

    w2 = w.reshape(w.shape[0], -1)
    gross = (w2[:-1] * r.reshape(r.shape[0], -1)[1:]).sum(axis=1)
    linear, impact = model._components(w)
    linear, impact = linear[:-1], impact[:-1]
    after_linear = gross - linear
    cov = np.cov(after_linear, impact, ddof=1)
    moments = _PnlMoments(
        n=int(gross.size),
        mean_g=float(after_linear.mean()),
        mean_u=float(impact.mean()),
        var_g=float(cov[0, 0]),
        var_u=float(cov[1, 1]),
        cov_gu=float(cov[0, 1]),
    )

    if model.dollar_volume is not None:
        base = model.participation(w, 1.0)[:-1]
        peak = float(base.max()) if base.size else 0.0
        max_part = grid * peak
    else:
        max_part = np.full(grid.shape, np.nan)

    sd_gross = float(gross.std(ddof=1))
    gross_sr = float(gross.mean()) / sd_gross if sd_gross > 0 else math.nan
    return _curve_from_moments(
        capitals=grid,
        moments=moments,
        linear_cost=float(linear.mean()),
        max_participation=max_part,
        gross_sharpe_annualized=gross_sr * math.sqrt(periods_per_year),
        periods_per_year=float(periods_per_year),
        impact_exponent=model.impact_exponent,
        impact_coef=model.impact_coef if model.has_impact else 0.0,
        impact_half_life=model.impact_half_life if model.has_impact else None,
        impact_decay_exponent=model.impact_decay_exponent if model.has_impact else None,
    )


def capacity_uncertainty(
    positions: Any,
    returns: Any,
    model: SlippageModel,
    *,
    volatility_error: float = 0.0,
    volume_error: float = 0.0,
    n_draws: int = 1_000,
    capital: float | None = None,
    target_sharpe: float | None = None,
    seed: int | np.random.Generator | None = None,
    periods_per_year: float = 252.0,
) -> CapacityUncertainty:
    """Distribution of capacity when each asset's ``sigma`` and ``V`` are off by a random factor.

    Parameters
    ----------
    positions, returns, model, periods_per_year:
        As for :func:`capacity_curve`. The model needs an impact term.
    volatility_error, volume_error:
        Standard deviation of the log error of each asset's ``volatility`` and
        ``dollar_volume``. The factors are lognormal with mean one (the
        model's inputs are unbiased estimates), independent across assets and
        constant over time; ``0.3`` is roughly a 30% error. An error common to
        every asset acts like one in ``impact_coef``
        (:meth:`CapacityCurve.impact_sensitivity`).
    n_draws:
        Number of draws of the per-asset factors.
    capital, target_sharpe:
        Optional: also report the net Sharpe ratio at this capital and the
        capacity at this annualised Sharpe ratio, in each draw.
    seed:
        Seed or generator for the factors.

    Returns
    -------
    CapacityUncertainty

    Notes
    -----
    Asset ``i``'s impact cost is linear in its displacement, also with decay,
    so the factors scale its column of the impact cost by
    ``c_i = e_i * f_i ** -beta`` and the impact series of a draw is
    ``b[t] = sum_i c_i b_i[t]``. Its mean, variance and covariance with the
    P&L follow from the per-asset means and covariances of ``b_i``, so every
    draw is exact without re-running the cost model (docs/design.md,
    section 8). Volume errors with mean one still raise the expected impact,
    by ``E[f ** -beta] > 1``.
    """
    if not model.has_impact:
        raise ValueError("capacity_uncertainty needs a model with market impact")
    for name, err in (("volatility_error", volatility_error), ("volume_error", volume_error)):
        if not (math.isfinite(err) and err >= 0):
            raise ValueError(f"{name} must be a non-negative number")
    if isinstance(n_draws, bool) or not isinstance(n_draws, int | np.integer) or n_draws < 1:
        raise ValueError("n_draws must be a positive integer")
    if capital is not None and not (math.isfinite(capital) and capital > 0):
        raise ValueError("capital must be a positive number")
    if target_sharpe is not None and not math.isfinite(target_sharpe):
        raise ValueError("target_sharpe must be finite")
    w = _as_positions(positions)
    r = _held_returns(w, returns)
    if w.shape[0] < 3:
        raise ValueError("need at least 3 bars")
    if periods_per_year <= 0:
        raise ValueError("periods_per_year must be positive")

    w2 = w.reshape(w.shape[0], -1)
    gross = (w2[:-1] * r.reshape(r.shape[0], -1)[1:]).sum(axis=1)
    linear, per_asset = model._asset_components(w)
    after_linear = gross - linear[:-1]
    b = per_asset[:-1]
    n, n_assets = b.shape

    rng = np.random.default_rng(seed)
    shape = (int(n_draws), n_assets)
    e = np.exp(volatility_error * rng.standard_normal(shape) - 0.5 * volatility_error**2)
    f = np.exp(volume_error * rng.standard_normal(shape) - 0.5 * volume_error**2)
    beta = model.impact_exponent
    c = e * f**-beta

    asset_mean = b.mean(axis=0)
    b_c = b - asset_mean
    h_c = after_linear - after_linear.mean()
    if n_assets <= n:
        cov_b = b_c.T @ b_c / (n - 1)
        var_u = np.einsum("dn,nm,dm->d", c, cov_b, c)
    else:
        series = b_c @ c.T
        var_u = (series * series).sum(axis=0) / (n - 1)
    mean_u = c @ asset_mean
    cov_gu = c @ (h_c @ b_c / (n - 1))

    total = float(asset_mean.sum())
    squares = float((asset_mean**2).sum())
    effective = total**2 / squares if total > 0 else math.nan

    def curve(mu: float, var: float, cov: float) -> CapacityCurve:
        moments = _PnlMoments(
            n=n,
            mean_g=float(after_linear.mean()),
            mean_u=mu,
            var_g=float(h_c @ h_c / (n - 1)),
            var_u=var,
            cov_gu=cov,
        )
        return _curve_from_moments(
            capitals=np.array([1.0 if capital is None else float(capital)]),
            moments=moments,
            linear_cost=float(linear[:-1].mean()),
            max_participation=np.full(1, np.nan),
            gross_sharpe_annualized=math.nan,
            periods_per_year=float(periods_per_year),
            impact_exponent=beta,
            impact_coef=model.impact_coef,
            impact_half_life=model.impact_half_life,
            impact_decay_exponent=model.impact_decay_exponent,
        )

    nominal = curve(total, float(b.sum(axis=1).var(ddof=1)), float(h_c @ b_c.sum(axis=1) / (n - 1)))
    draws = [
        curve(float(m), float(v), float(k)) for m, v, k in zip(mean_u, var_u, cov_gu, strict=True)
    ]
    nan = np.full(len(draws), np.nan)
    return CapacityUncertainty(
        break_even_capital=np.array([d.break_even_capital for d in draws]),
        profit_maximizing_capital=np.array([d.profit_maximizing_capital for d in draws]),
        capacity=nan
        if target_sharpe is None
        else np.array([d.capacity(target_sharpe) for d in draws]),
        sharpe_annualized=nan
        if capital is None
        else np.array([d.sharpe_annualized[0] for d in draws]),
        nominal_break_even_capital=nominal.break_even_capital,
        nominal_capacity=math.nan if target_sharpe is None else nominal.capacity(target_sharpe),
        nominal_sharpe_annualized=math.nan
        if capital is None
        else float(nominal.sharpe_annualized[0]),
        volatility_scale=e,
        volume_scale=f,
        volatility_error=float(volatility_error),
        volume_error=float(volume_error),
        effective_assets=effective,
        capital=None if capital is None else float(capital),
        target_sharpe=None if target_sharpe is None else float(target_sharpe),
        impact_exponent=beta,
    )


def _curve_from_moments(
    *,
    capitals: NDArray[np.float64],
    moments: _PnlMoments,
    linear_cost: float,
    max_participation: NDArray[np.float64],
    gross_sharpe_annualized: float,
    periods_per_year: float,
    impact_exponent: float,
    impact_coef: float,
    impact_half_life: float | None,
    impact_decay_exponent: float | None,
) -> CapacityCurve:
    beta = impact_exponent
    if moments.mean_g <= 0:
        break_even = 0.0
    elif moments.mean_u <= 0:
        # No impact term, or decaying impact that pays the strategy on average
        # (possible for impact_exponent < 1, docs/design.md section 8): the
        # mean net return never falls to zero.
        break_even = math.inf
    else:
        break_even = (moments.mean_g / moments.mean_u) ** (1.0 / beta)

    s = capitals**beta
    sharpe = moments.sharpe(s)
    return CapacityCurve(
        capitals=capitals,
        sharpe=sharpe,
        sharpe_annualized=sharpe * math.sqrt(periods_per_year),
        mean_return_annualized=(moments.mean_g - s * moments.mean_u) * periods_per_year,
        cost_annualized=(linear_cost + s * moments.mean_u) * periods_per_year,
        max_participation=max_participation,
        gross_sharpe_annualized=gross_sharpe_annualized,
        break_even_capital=float(break_even),
        n_obs=moments.n,
        periods_per_year=periods_per_year,
        impact_exponent=beta,
        impact_coef=impact_coef,
        impact_half_life=impact_half_life,
        impact_decay_exponent=impact_decay_exponent,
        _moments=moments,
        _linear_cost=linear_cost,
    )
