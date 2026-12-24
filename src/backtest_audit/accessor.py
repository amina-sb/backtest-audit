"""pandas accessors: ``df.audit`` and ``s.audit``.

Importing this module registers an ``audit`` accessor on pandas DataFrames
(one column per configuration, one row per period) and Series (one return
series)::

    import backtest_audit.accessor  # registers .audit

    trials.audit.sharpe()            # Series indexed by configuration
    trials.audit.overfitting()       # OverfittingAudit
    trials["mom_20"].audit.psr()     # float

The accessors are thin wrappers over the functional API. What they add is
labels: per-configuration results come back as Series or DataFrames indexed
by the column names, ``selected=`` takes a column label, and
``periods_per_year`` is inferred from a ``DatetimeIndex`` when it is not
given. Nothing is dropped or filled: a NaN in the returns raises, as in the
functional API, because silently shortening a series changes ``T`` and every
statistic that depends on it.

pandas is an optional dependency, so the package does not import this module
itself.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

__all__ = ["infer_periods_per_year"]

# Conventional observations per year, in the order they are tried when snapping
# an estimate. 252 trading days, 365 calendar days (markets that never close).
_STANDARD_FREQUENCIES = (252.0, 365.0, 52.0, 12.0, 4.0, 1.0)
_SNAP_TOLERANCE = 0.05
_DAYS_PER_YEAR = 365.25


def infer_periods_per_year(index: Any) -> float | None:
    """Observations per year implied by a ``DatetimeIndex``.

    The estimate is ``(n - 1) / span`` with the span in years, so holidays and
    a few missing bars do not matter, unlike :func:`pandas.infer_freq`, which
    gives up on a trading calendar. An estimate within 5% of a conventional
    frequency is snapped to it: 252 (trading days, including business days
    that skip no holidays, 261 a year), 365 (calendar days), 52, 12, 4 or 1.
    Anything else, such as intraday bars, is returned unrounded.

    Returns ``None`` when ``index`` is not a sorted ``DatetimeIndex`` with at
    least three distinct timestamps.
    """
    if not isinstance(index, pd.DatetimeIndex) or len(index) < 3:
        return None
    if not index.is_monotonic_increasing or not index.is_unique:
        return None
    span_days = (index[-1] - index[0]) / pd.Timedelta(days=1)
    estimate = (len(index) - 1) / (span_days / _DAYS_PER_YEAR)
    for standard in _STANDARD_FREQUENCIES:
        if abs(estimate / standard - 1.0) <= _SNAP_TOLERANCE:
            return standard
    return float(estimate)
