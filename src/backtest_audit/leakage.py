"""Look-ahead (future information) leakage checks for signal pipelines.

A trading signal for time ``t`` may only use data available at ``t``. Bugs
that break this rule are easy to write and hard to see: a centred rolling
window, normalising with full-sample statistics, ``bfill``, a ``shift(-1)``
or a join on the wrong timestamp. The backtest then looks great and the live
strategy does not.

:func:`future_perturbation_test` checks the rule directly, treating the signal
pipeline as a black box: it changes the data *after* a cut-off time and
verifies that the signal *up to* that time does not move. Any change is proof
that the pipeline reads the future.

:func:`signal_delay_profile` looks at the same problem from the results side:
it re-times a finished signal against returns with 0, 1, 2, ... bars of extra
execution delay. Real edges decay gradually; an edge that is implausibly large
at the reported timing and vanishes after one extra bar usually means the
signal and the returns are misaligned by one bar.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

from backtest_audit.costs import _held_returns

__all__ = [
    "DelayProfile",
    "LeakageViolation",
    "PerturbationResult",
    "future_perturbation_test",
    "signal_delay_profile",
]


@dataclass(frozen=True)
class LeakageViolation:
    """Evidence of look-ahead at one cut-off.

    Attributes
    ----------
    cutoff:
        Last row index left untouched; rows ``cutoff + 1`` onward were perturbed.
    first_changed:
        Earliest row index ``<= cutoff`` whose signal changed.
    n_changed:
        Number of rows ``<= cutoff`` whose signal changed.
    max_abs_change:
        Largest absolute change among those rows (``inf`` if a value switched
        between NaN and a number).
    """

    cutoff: int
    first_changed: int
    n_changed: int
    max_abs_change: float


@dataclass(frozen=True)
class PerturbationResult:
    """Outcome of :func:`future_perturbation_test`."""

    passed: bool
    cutoffs: tuple[int, ...]
    n_trials_per_cutoff: int
    violations: tuple[LeakageViolation, ...] = field(default_factory=tuple)

    @property
    def leak_horizon(self) -> int | None:
        """Largest observed distance ``cutoff - first_changed + 1``.

        A ``shift(-1)`` gives 1; a centred window of width ``w`` gives about
        ``w // 2``; full-sample normalisation gives the whole history. ``None``
        when no leak was found.
        """
        if not self.violations:
            return None
        return max(v.cutoff - v.first_changed + 1 for v in self.violations)

    def summary(self) -> str:
        """One-paragraph human-readable verdict."""
        if self.passed:
            return (
                f"No look-ahead detected: the signal up to each of {len(self.cutoffs)} "
                f"cut-offs was unchanged when later data was perturbed "
                f"({self.n_trials_per_cutoff} perturbation(s) per cut-off)."
            )
        v = self.violations[0]
        return (
            f"LOOK-AHEAD DETECTED at {len(self.violations)} of {len(self.cutoffs)} cut-offs. "
            f"Example: perturbing rows after {v.cutoff} changed {v.n_changed} signal "
            f"value(s) at or before it, the earliest at row {v.first_changed} "
            f"(max change {v.max_abs_change:.3g}). Leak horizon: {self.leak_horizon} row(s)."
        )


def _to_float_input(data: Any) -> Any:
    """Copy the input as floats, keeping pandas containers as pandas."""
    if hasattr(data, "iloc") and hasattr(data, "astype"):
        return data.astype(float)
    arr = np.array(data, dtype=np.float64)
    if arr.ndim not in (1, 2):
        raise ValueError(f"data must be 1-D or 2-D with time on axis 0, got shape {arr.shape}")
    return arr


def _n_rows(data: Any) -> int:
    return int(len(data))


def _perturb_after(
    data: Any, cutoff: int, rng: np.random.Generator, scale: float, direction: float
) -> Any:
    """Return a copy of ``data`` with rows after ``cutoff`` multiplicatively perturbed.

    Each future value is multiplied by ``exp(direction * |e|)`` with
    ``e ~ N(0, scale)``. Multiplicative factors keep signs (prices stay
    positive, logs stay defined) while changing levels, ordering and moments;
    a fixed direction per trial guarantees that alternating trials move the
    future both up and down, so threshold-type leaks (``sign`` of the next
    return, a breakout above tomorrow's high) are triggered reliably.
    """
    if hasattr(data, "iloc"):
        out = data.copy(deep=True)
        future = np.asarray(out.iloc[cutoff + 1 :], dtype=np.float64)
        factors = np.exp(direction * np.abs(rng.normal(0.0, scale, size=future.shape)))
        out.iloc[cutoff + 1 :] = future * factors
        return out
    out = np.array(data, dtype=np.float64, copy=True)
    future = out[cutoff + 1 :]
    out[cutoff + 1 :] = future * np.exp(direction * np.abs(rng.normal(0.0, scale, future.shape)))
    return out


def _as_signal(value: Any, n_rows: int) -> NDArray[np.float64]:
    sig = np.asarray(value, dtype=np.float64)
    if sig.ndim == 0 or sig.shape[0] != n_rows:
        raise ValueError(
            f"signal_fn must return one value (or row) per input row: expected "
            f"length {n_rows}, got shape {sig.shape}"
        )
    return sig


def _compare(
    base: NDArray[np.float64], pert: NDArray[np.float64], rtol: float, atol: float
) -> NDArray[np.bool_]:
    """Per-row mask of rows whose signal changed."""
    both_nan = np.isnan(base) & np.isnan(pert)
    close = np.isclose(base, pert, rtol=rtol, atol=atol) | both_nan
    if close.ndim > 1:
        close = close.reshape(close.shape[0], -1).all(axis=1)
    return ~close


def future_perturbation_test(
    signal_fn: Callable[[Any], Any],
    data: Any,
    *,
    cutoffs: Sequence[int] | None = None,
    n_cutoffs: int = 10,
    n_trials: int = 2,
    min_history: int | None = None,
    scale: float = 0.5,
    rtol: float = 1e-9,
    atol: float = 1e-12,
    seed: int | None = 0,
) -> PerturbationResult:
    """Detect look-ahead by perturbing the future and watching the past.

    For each cut-off ``c``, rows ``c + 1, ...`` of ``data`` are multiplied by
    random factors - all above 1 in even-numbered trials, all below 1 in
    odd-numbered ones - and ``signal_fn`` is re-run. A causal pipeline
    produces exactly the same signal for rows ``0..c``; any difference means
    the signal at some time used data from later times.

    Parameters
    ----------
    signal_fn:
        Function mapping the full data set to a signal with one value (or
        one row, e.g. per-asset weights) per input row. It receives data of
        the same kind as ``data`` (NumPy array, pandas Series or DataFrame),
        converted to float. It must be deterministic.
    data:
        Time-ordered inputs, time on axis 0: prices, returns or features.
        All columns must be numeric.
    cutoffs:
        Explicit cut-off row indices. If omitted, ``n_cutoffs`` evenly
        spaced cut-offs between ``min_history`` and the second-to-last row
        are used.
    n_cutoffs:
        Number of automatically chosen cut-offs.
    n_trials:
        Random perturbations per cut-off, alternating upward and downward;
        keep it at 2 or more so both directions are tried.
    min_history:
        Earliest automatic cut-off; defaults to 10% of the rows (at least 1),
        so warm-up periods are skipped.
    scale:
        Scale of the log perturbation factors (``|N(0, scale)|``).
    rtol, atol:
        Tolerances for deciding that a signal value is unchanged.
    seed:
        Seed for the perturbations, for reproducible results.

    Returns
    -------
    PerturbationResult
        ``passed`` is ``False`` if any signal value at or before a cut-off
        changed.

    Notes
    -----
    The test can prove leakage but not its absence: a pipeline that only
    looks ahead under conditions the perturbations never trigger (e.g. a
    threshold that the perturbed data never crosses) can slip through. More
    cut-offs and trials make that less likely.
    """
    x = _to_float_input(data)
    n = _n_rows(x)
    if n < 3:
        raise ValueError("data needs at least 3 rows")
    if n_trials < 1:
        raise ValueError("n_trials must be at least 1")

    base = _as_signal(signal_fn(x), n)
    again = _as_signal(signal_fn(_to_float_input(data)), n)
    if _compare(base, again, rtol, atol).any():
        raise ValueError(
            "signal_fn is not deterministic: two runs on identical data differ "
            "(fix its random seed before testing for look-ahead)"
        )

    if cutoffs is None:
        start = max(1, int(0.1 * n)) if min_history is None else int(min_history)
        stop = n - 2
        if start > stop:
            raise ValueError(f"min_history={start} leaves no room for cut-offs in {n} rows")
        cuts = sorted({int(c) for c in np.linspace(start, stop, num=max(1, n_cutoffs))})
    else:
        cuts = sorted({int(c) for c in cutoffs})
        if any(c < 0 or c > n - 2 for c in cuts):
            raise ValueError(f"cut-offs must lie in [0, {n - 2}]")

    rng = np.random.default_rng(seed)
    violations: list[LeakageViolation] = []
    for c in cuts:
        changed = np.zeros(c + 1, dtype=bool)
        max_change = 0.0
        for trial in range(n_trials):
            direction = 1.0 if trial % 2 == 0 else -1.0
            pert = _as_signal(signal_fn(_perturb_after(x, c, rng, scale, direction)), n)
            mask = _compare(base[: c + 1], pert[: c + 1], rtol, atol)
            if mask.any():
                changed |= mask
                diff = np.abs(base[: c + 1][mask] - pert[: c + 1][mask])
                diff = np.where(np.isnan(diff), np.inf, diff)
                max_change = max(max_change, float(np.max(diff)))
        if changed.any():
            violations.append(
                LeakageViolation(
                    cutoff=c,
                    first_changed=int(np.argmax(changed)),
                    n_changed=int(changed.sum()),
                    max_abs_change=max_change,
                )
            )

    return PerturbationResult(
        passed=not violations,
        cutoffs=tuple(cuts),
        n_trials_per_cutoff=n_trials,
        violations=tuple(violations),
    )


@dataclass(frozen=True)
class DelayProfile:
    """Strategy performance as a function of execution delay.

    Attributes
    ----------
    delays:
        Extra bars of delay, starting at ``-1``. Delay ``0`` is the standard
        alignment (position chosen at the close of bar ``t`` earns the return
        of bar ``t + 1``); delay ``-1`` is the *same-bar* alignment (earns the
        return of bar ``t``), which is only achievable with look-ahead.
    sharpe:
        Per-period Sharpe ratio of the strategy at each delay.
    sharpe_annualized:
        The same, annualised with ``periods_per_year``.
    t_stat:
        ``sharpe * sqrt(n)`` at each delay, ``n`` = number of strategy returns.
    warnings:
        Human-readable reasons the timing looks suspicious (empty if none).
    """

    delays: NDArray[np.int64]
    sharpe: NDArray[np.float64]
    sharpe_annualized: NDArray[np.float64]
    t_stat: NDArray[np.float64]
    warnings: tuple[str, ...]

    @property
    def suspicious(self) -> bool:
        """``True`` if any timing heuristic fired."""
        return bool(self.warnings)

    def at(self, delay: int) -> float:
        """Annualised Sharpe ratio at a given delay."""
        idx = np.flatnonzero(self.delays == delay)
        if idx.size == 0:
            raise KeyError(f"delay {delay} not in profile {self.delays.tolist()}")
        return float(self.sharpe_annualized[idx[0]])


def _strategy_returns(
    signal: NDArray[np.float64], returns: NDArray[np.float64], delay: int
) -> NDArray[np.float64]:
    """``sum_assets signal[t - 1 - delay] * returns[t]`` over valid ``t``."""
    lag = 1 + delay
    if lag == 0:
        pnl = signal * returns
    else:
        pnl = signal[:-lag] * returns[lag:]
    return pnl.reshape(pnl.shape[0], -1).sum(axis=1)


def signal_delay_profile(
    signal: Any,
    returns: Any,
    *,
    max_delay: int = 5,
    periods_per_year: float = 252.0,
    max_plausible_sharpe: float = 4.0,
    collapse_ratio: float = 0.25,
    min_t_stat: float = 3.0,
) -> DelayProfile:
    """Sharpe ratio of a signal re-timed with increasing execution delay.

    Parameters
    ----------
    signal:
        Positions (or weights) decided at the end of each bar, shape ``(T,)``
        or ``(T, N)`` for ``N`` assets. NaN means no position.
    returns:
        Per-bar asset returns aligned with ``signal`` (``returns[t]`` is the
        return realised over bar ``t``), same shape. NaN (asset not listed) is
        allowed where the signal holds no position into the bar at delay 0;
        re-timed positions on such bars earn zero.
    max_delay:
        Largest extra delay to evaluate.
    periods_per_year:
        Bars per year, for annualisation.
    max_plausible_sharpe:
        Annualised Sharpe ratio at delay 0 above which a warning is raised.
    collapse_ratio, min_t_stat:
        Warn when the delay-0 edge is significant (``t >= min_t_stat``) but
        the delay-1 Sharpe ratio is below ``collapse_ratio`` times it.

    Returns
    -------
    DelayProfile

    Notes
    -----
    These are heuristics. Very short-horizon effects (e.g. intraday reversal)
    can legitimately decay within a bar; the warnings mean "check the timing",
    not "this is leakage". Use :func:`future_perturbation_test` for proof.
    """
    sig = np.nan_to_num(np.asarray(signal, dtype=np.float64), nan=0.0)
    ret = np.asarray(returns, dtype=np.float64)
    if sig.shape != ret.shape or sig.ndim not in (1, 2):
        raise ValueError(
            f"signal and returns must have the same 1-D or 2-D shape, got {sig.shape} "
            f"and {ret.shape}"
        )
    # The standard timing must not hold an unlisted asset; a re-timed position
    # that lands on one could not have been traded, so it earns nothing.
    ret = _held_returns(sig, ret)
    if max_delay < 1:
        raise ValueError("max_delay must be at least 1")
    if sig.shape[0] < max_delay + 10:
        raise ValueError(f"need at least {max_delay + 10} bars for max_delay={max_delay}")

    delays = np.arange(-1, max_delay + 1)
    sharpe = np.empty(delays.size)
    t_stat = np.empty(delays.size)
    for i, d in enumerate(delays):
        pnl = _strategy_returns(sig, ret, int(d))
        sd = pnl.std(ddof=1)
        sharpe[i] = pnl.mean() / sd if sd > 0 else 0.0
        t_stat[i] = sharpe[i] * np.sqrt(pnl.size)
    ann = sharpe * np.sqrt(periods_per_year)

    warnings: list[str] = []
    sr0, sr1, t0 = ann[1], ann[2], t_stat[1]
    if sr0 > max_plausible_sharpe:
        warnings.append(
            f"annualised Sharpe {sr0:.2f} at the standard timing exceeds "
            f"{max_plausible_sharpe:.1f}; verify signals use only data available "
            f"before each trade"
        )
    if t0 >= min_t_stat and sr1 < collapse_ratio * sr0:
        warnings.append(
            f"edge collapses with one extra bar of delay (Sharpe {sr0:.2f} -> {sr1:.2f}); "
            f"typical of signals aligned with the return they predict"
        )
    return DelayProfile(
        delays=delays,
        sharpe=sharpe,
        sharpe_annualized=ann,
        t_stat=t_stat,
        warnings=tuple(warnings),
    )
