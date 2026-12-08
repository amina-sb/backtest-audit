"""Survivorship-bias hints for multi-asset backtest universes.

A backtest universe built from *today's* constituents (of an index, an
exchange, a fund database) silently drops every asset that was delisted,
merged away or removed along the way - usually the losers. Returns look
better than anything a trader could have achieved at the time.

Survivorship bias cannot be proven from prices alone, but its fingerprints
are visible in the shape of the universe: assets that enter but never leave,
or a long history in which nobody leaves at all. :func:`survivorship_hints`
looks for those fingerprints in a ``(T, N)`` price (or return) panel where
NaN marks periods in which an asset was not part of the universe.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

__all__ = ["SurvivorshipReport", "UniverseHint", "survivorship_hints"]

Severity = Literal["info", "warn"]


@dataclass(frozen=True)
class UniverseHint:
    """One observation about the universe."""

    code: str
    severity: Severity
    message: str


@dataclass(frozen=True)
class SurvivorshipReport:
    """Shape of an asset universe over time and the hints derived from it.

    Attributes
    ----------
    n_periods, n_assets:
        Panel dimensions (assets with no data at all are excluded from
        ``n_assets`` and reported as a hint).
    years:
        ``n_periods / periods_per_year``.
    universe_size:
        Number of assets with data in each period.
    entered:
        Assets whose first observation is after the start of the panel.
    exited:
        Assets whose last observation is before the end of the panel.
    with_gaps:
        Assets with missing values between their first and last observation.
    hints:
        Findings, most important first.
    """

    n_periods: int
    n_assets: int
    years: float
    universe_size: NDArray[np.int64]
    entered: tuple[Any, ...]
    exited: tuple[Any, ...]
    with_gaps: tuple[Any, ...]
    hints: tuple[UniverseHint, ...]

    @property
    def suspicious(self) -> bool:
        """``True`` if any hint has severity ``"warn"``."""
        return any(h.severity == "warn" for h in self.hints)

    def summary(self) -> str:
        """Human-readable summary."""
        head = (
            f"Universe: {self.n_assets} assets over {self.n_periods} periods "
            f"({self.years:.1f} years); {len(self.entered)} entered, "
            f"{len(self.exited)} exited, {len(self.with_gaps)} with gaps."
        )
        lines = [head] + [f"  [{h.severity.upper()}] {h.message}" for h in self.hints]
        return "\n".join(lines)


def _labels(data: Any, n: int) -> list[Any]:
    cols = getattr(data, "columns", None)
    return list(cols) if cols is not None else list(range(n))


def survivorship_hints(
    panel: Any,
    *,
    periods_per_year: float = 252.0,
    min_years: float = 3.0,
    min_assets: int = 20,
    edge_tolerance: int = 5,
) -> SurvivorshipReport:
    """Look for survivorship-bias fingerprints in a ``(T, N)`` asset panel.

    Parameters
    ----------
    panel:
        Prices or returns, time on axis 0 and one column per asset; NaN means
        the asset was not in the universe in that period. A pandas DataFrame
        keeps its column labels in the report.
    periods_per_year:
        Periods per year, used to express the history length in years.
    min_years, min_assets:
        The "nobody ever leaves" warning is only raised for histories of at
        least ``min_years`` with at least ``min_assets`` assets; smaller
        panels can legitimately have no exits.
    edge_tolerance:
        Assets starting within this many periods of the first row (or ending
        within this many of the last row) are not counted as entering
        (exiting), to ignore ragged data edges.

    Returns
    -------
    SurvivorshipReport
    """
    x = np.asarray(panel, dtype=np.float64)
    if x.ndim != 2:
        raise ValueError(f"panel must be 2-D (T, N), got shape {x.shape}")
    t, n_cols = x.shape
    if t < 2 or n_cols < 1:
        raise ValueError("panel needs at least 2 periods and 1 asset")
    if periods_per_year <= 0:
        raise ValueError("periods_per_year must be positive")
    labels = _labels(panel, n_cols)

    avail = np.isfinite(x)
    has_data = avail.any(axis=0)
    first = np.where(has_data, np.argmax(avail, axis=0), -1)
    last = np.where(has_data, t - 1 - np.argmax(avail[::-1], axis=0), -1)
    span = np.where(has_data, last - first + 1, 0)
    gaps = has_data & (avail.sum(axis=0) < span)

    entered = tuple(labels[j] for j in range(n_cols) if has_data[j] and first[j] > edge_tolerance)
    exited = tuple(
        labels[j] for j in range(n_cols) if has_data[j] and last[j] < t - 1 - edge_tolerance
    )
    with_gaps = tuple(labels[j] for j in range(n_cols) if gaps[j])
    n_assets = int(has_data.sum())
    years = t / periods_per_year

    hints: list[UniverseHint] = []
    if n_assets >= min_assets and years >= min_years and not exited:
        if entered:
            msg = (
                f"{len(entered)} assets join the universe but none of the {n_assets} ever "
                f"leaves over {years:.1f} years - typical of a universe back-filled from "
                f"current constituents. Include delisted and removed assets."
            )
        else:
            msg = (
                f"None of the {n_assets} assets leaves the universe over {years:.1f} years. "
                f"Real universes lose members to delistings, mergers and index deletions; "
                f"a universe built from today's constituents overstates returns."
            )
        hints.append(UniverseHint("no_exits", "warn", msg))
    elif not exited and n_assets > 0:
        hints.append(
            UniverseHint(
                "no_exits_short",
                "info",
                f"No asset leaves the universe, but the panel is too small "
                f"({n_assets} assets, {years:.1f} years) to call this suspicious.",
            )
        )
    if with_gaps:
        hints.append(
            UniverseHint(
                "gaps",
                "info",
                f"{len(with_gaps)} assets have missing values inside their listed period. "
                f"Forward-filling hides suspensions; dropping rows can bias returns.",
            )
        )
    n_empty = n_cols - n_assets
    if n_empty:
        hints.append(
            UniverseHint("empty_columns", "info", f"{n_empty} columns contain no data at all.")
        )

    return SurvivorshipReport(
        n_periods=t,
        n_assets=n_assets,
        years=years,
        universe_size=avail.sum(axis=1).astype(np.int64),
        entered=entered,
        exited=exited,
        with_gaps=with_gaps,
        hints=tuple(hints),
    )
