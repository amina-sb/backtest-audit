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

from collections.abc import Hashable
from typing import Any, Literal

import numpy as np
import pandas as pd

from backtest_audit.bootstrap import SharpeInterval, sharpe_confidence_interval
from backtest_audit.hac import sharpe_hac_standard_error
from backtest_audit.haircut import HaircutMethod, haircut_sharpe_ratios
from backtest_audit.overfitting import OverfittingAudit, audit_overfitting
from backtest_audit.pbo import PBOResult, probability_of_backtest_overfitting
from backtest_audit.sharpe import min_track_record_length, probabilistic_sharpe_ratio
from backtest_audit.stats import annualize_sharpe, as_returns, return_moments, sharpe_ratio

__all__ = ["DataFrameAuditAccessor", "SeriesAuditAccessor", "infer_periods_per_year"]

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


def _periods(obj: pd.Series | pd.DataFrame, periods_per_year: float | None) -> float:
    if periods_per_year is not None:
        return float(periods_per_year)
    inferred = infer_periods_per_year(obj.index)
    return 252.0 if inferred is None else inferred


@pd.api.extensions.register_series_accessor("audit")
class SeriesAuditAccessor:
    """``s.audit``: Sharpe-ratio inference on one return series.

    ``periods_per_year`` defaults to :func:`infer_periods_per_year` of the
    index, and to 252 when the index is not a ``DatetimeIndex``.
    """

    def __init__(self, series: pd.Series) -> None:
        self._s = series

    def _returns(self) -> np.ndarray[Any, np.dtype[np.float64]]:
        name = "returns" if self._s.name is None else f"returns of {self._s.name!r}"
        return as_returns(self._s.to_numpy(dtype=np.float64, na_value=np.nan), name=name)

    def periods_per_year(self) -> float:
        """Observations per year used for annualising."""
        return _periods(self._s, None)

    def sharpe(self, *, annualize: bool = False, periods_per_year: float | None = None) -> float:
        """Per-period Sharpe ratio, or annualised with ``annualize=True``."""
        sr = sharpe_ratio(self._returns())
        return annualize_sharpe(sr, _periods(self._s, periods_per_year)) if annualize else sr

    def psr(
        self, *, benchmark: float = 0.0, standard_error: Literal["iid", "hac"] = "iid"
    ) -> float:
        """Probabilistic Sharpe ratio against a per-period ``benchmark``.

        ``standard_error="hac"`` uses
        :func:`~backtest_audit.hac.sharpe_hac_standard_error` instead of the
        i.i.d. formula, for serially dependent returns.
        """
        r = self._returns()
        mom = return_moments(r)
        if standard_error == "iid":
            se = None
        elif standard_error == "hac":
            se = sharpe_hac_standard_error(r)
        else:
            raise ValueError(f"standard_error must be 'iid' or 'hac', got {standard_error!r}")
        return probabilistic_sharpe_ratio(
            mom.sharpe,
            mom.n_obs,
            benchmark=benchmark,
            skew=mom.skew,
            kurtosis=mom.kurtosis,
            standard_error=se,
        )

    def min_track_record_length(self, *, benchmark: float = 0.0, confidence: float = 0.95) -> float:
        """Observations needed for ``PSR(benchmark) >= confidence``, in periods."""
        mom = return_moments(self._returns())
        return min_track_record_length(
            mom.sharpe,
            benchmark=benchmark,
            skew=mom.skew,
            kurtosis=mom.kurtosis,
            confidence=confidence,
        )

    def sharpe_interval(self, **kwargs: Any) -> SharpeInterval:
        """Block-bootstrap confidence interval of the Sharpe ratio.

        Keyword arguments go to :func:`~backtest_audit.bootstrap.sharpe_confidence_interval`.
        """
        return sharpe_confidence_interval(self._returns(), **kwargs)


@pd.api.extensions.register_dataframe_accessor("audit")
class DataFrameAuditAccessor:
    """``df.audit``: audits of a strategy search, one column per configuration.

    Per-configuration results are indexed by the column labels. Include every
    configuration that was tried, as for the functional API.
    """

    def __init__(self, frame: pd.DataFrame) -> None:
        self._df = frame

    def _matrix(self) -> np.ndarray[Any, np.dtype[np.float64]]:
        m = self._df.to_numpy(dtype=np.float64, na_value=np.nan)
        if not np.all(np.isfinite(m)):
            bad = [str(c) for c in self._df.columns[~np.isfinite(m).all(axis=0)]]
            raise ValueError(
                f"returns contain NaN or infinite values in {', '.join(bad[:5])}"
                f"{' ...' if len(bad) > 5 else ''}; align and clean them first"
            )
        return m

    def _column(self, label: Hashable) -> int:
        loc = self._df.columns.get_loc(label)
        if not isinstance(loc, int):
            raise ValueError(f"column label {label!r} is not unique")
        return loc

    def _per_column(self, values: Any, name: str) -> pd.Series:
        return pd.Series(values, index=self._df.columns, name=name, dtype=np.float64)

    def periods_per_year(self) -> float:
        """Observations per year used for annualising."""
        return _periods(self._df, None)

    def sharpe(
        self, *, annualize: bool = False, periods_per_year: float | None = None
    ) -> pd.Series:
        """Sharpe ratio of every configuration (per period unless ``annualize``)."""
        self._matrix()
        values = [s.audit.sharpe() for _, s in self._df.items()]
        if annualize:
            k = _periods(self._df, periods_per_year)
            values = [annualize_sharpe(v, k) for v in values]
        return self._per_column(values, "sharpe")

    def psr(
        self, *, benchmark: float = 0.0, standard_error: Literal["iid", "hac"] = "iid"
    ) -> pd.Series:
        """Probabilistic Sharpe ratio of every configuration, each on its own.

        This ignores the search; use :meth:`overfitting` for the deflated
        Sharpe ratio of the selected configuration.
        """
        self._matrix()
        values = [
            s.audit.psr(benchmark=benchmark, standard_error=standard_error)
            for _, s in self._df.items()
        ]
        return self._per_column(values, "psr")

    def min_track_record_length(
        self, *, benchmark: float = 0.0, confidence: float = 0.95
    ) -> pd.Series:
        """Minimum track record length of every configuration, in periods."""
        self._matrix()
        values = [
            s.audit.min_track_record_length(benchmark=benchmark, confidence=confidence)
            for _, s in self._df.items()
        ]
        return self._per_column(values, "min_track_record_length")

    def haircut(
        self,
        *,
        method: HaircutMethod = "bhy",
        n_tests: int | None = None,
        two_sided: bool = True,
        seed: int | None = 0,
    ) -> pd.DataFrame:
        """Multiple-testing haircut of every configuration's Sharpe ratio.

        Columns ``sharpe``, ``haircut_sharpe``, ``haircut``, ``p_value`` and
        ``adjusted_p_value``, one row per configuration (see
        :func:`~backtest_audit.haircut.haircut_sharpe_ratios`). The max-T
        methods get the correlation of the columns.
        """
        m = self._matrix()
        sd = m.std(axis=0, ddof=1)
        if np.any(sd == 0):
            raise ValueError("at least one configuration has zero variance")
        sharpes = m.mean(axis=0) / sd
        corr = np.corrcoef(m, rowvar=False) if method.startswith("maxt") else None
        res = haircut_sharpe_ratios(
            sharpes,
            m.shape[0],
            method=method,
            n_tests=n_tests,
            two_sided=two_sided,
            correlation=corr,
            seed=seed,
        )
        return pd.DataFrame(
            {
                "sharpe": res.sharpe,
                "haircut_sharpe": res.haircut_sharpe,
                "haircut": res.haircut,
                "p_value": res.p_value,
                "adjusted_p_value": res.adjusted_p_value,
            },
            index=self._df.columns,
        )

    def pbo(self, **kwargs: Any) -> PBOResult:
        """Probability of backtest overfitting, see
        :func:`~backtest_audit.pbo.probability_of_backtest_overfitting`.

        ``result.selected`` holds column positions; ``df.columns[result.selected]``
        gives the labels.
        """
        return probability_of_backtest_overfitting(self._matrix(), **kwargs)

    def overfitting(
        self,
        *,
        selected: Hashable | None = None,
        periods_per_year: float | None = None,
        **kwargs: Any,
    ) -> OverfittingAudit:
        """Graded overfitting audit, see :func:`~backtest_audit.overfitting.audit_overfitting`.

        ``selected`` is a column label; the result's ``selected`` is its
        position.
        """
        position = None if selected is None else self._column(selected)
        return audit_overfitting(
            self._matrix(),
            selected=position,
            periods_per_year=_periods(self._df, periods_per_year),
            **kwargs,
        )
