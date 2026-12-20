"""Inline SVG line charts for the HTML report.

Just enough plotting for the report's curves (Sharpe ratio against delay,
cost or capital): linear or log x axis, 1-2-5 ticks, dashed reference lines
and gaps at non-finite values. The SVG has no ids, scripts or fonts and takes
its colours from the page's CSS classes, so it follows the report's light and
dark themes and several charts can share a page.
"""

from __future__ import annotations

import html
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

__all__ = ["Series", "VLine", "line_chart", "linear_ticks", "log_ticks"]

WIDTH, HEIGHT = 640, 260
_LEFT, _RIGHT, _TOP, _BOTTOM = 56, 16, 28, 44
_NEAR = 120  # px; reference lines closer than this get labels on opposite sides


@dataclass(frozen=True)
class Series:
    """One curve: a line through the finite points, dots on them, or both."""

    x: Sequence[float]
    y: Sequence[float]
    points: bool = False
    line: bool = True


@dataclass(frozen=True)
class VLine:
    """Dashed vertical reference line with a short label."""

    x: float
    label: str


def linear_ticks(lo: float, hi: float, target: int = 5) -> list[float]:
    """Round tick values (1, 2 or 5 times a power of ten) covering ``[lo, hi]``."""
    if not (math.isfinite(lo) and math.isfinite(hi)) or hi <= lo:
        raise ValueError("need finite lo < hi")
    raw = (hi - lo) / max(target - 1, 1)
    mag = 10.0 ** math.floor(math.log10(raw))
    step = next(m * mag for m in (1.0, 2.0, 5.0, 10.0) if m * mag >= raw)
    first = math.floor(lo / step + 1e-9)
    last = math.ceil(hi / step - 1e-9)
    # multiply instead of accumulating, so 0.1 * 3 does not drift to 0.30000000000000004
    return [round(k * step, 12) for k in range(first, last + 1)]


def log_ticks(lo: float, hi: float) -> list[float]:
    """Powers of ten inside ``[lo, hi]``; adds 2 and 5 times each power when
    the range spans less than three decades, so a short axis still gets ticks."""
    if not (lo > 0 and math.isfinite(hi)) or hi <= lo:
        raise ValueError("need 0 < lo < hi < inf")
    e_lo = math.floor(math.log10(lo) + 1e-9)
    e_hi = math.ceil(math.log10(hi) - 1e-9)
    mults = (1.0,) if math.log10(hi / lo) >= 3 else (1.0, 2.0, 5.0)
    ticks = [m * 10.0**e for e in range(e_lo, e_hi + 1) for m in mults]
    return [t for t in ticks if lo * (1 - 1e-9) <= t <= hi * (1 + 1e-9)]


def _decimals(ticks: Sequence[float]) -> int:
    step = min(b - a for a, b in zip(ticks, ticks[1:], strict=False))
    return max(0, -math.floor(math.log10(step) + 1e-9))


def _fmt(v: float) -> str:
    return f"{v:.1f}".rstrip("0").rstrip(".")


def _segments(xs: Sequence[float], ys: Sequence[float]) -> list[list[tuple[float, float]]]:
    """Split a curve at non-finite values."""
    out: list[list[tuple[float, float]]] = [[]]
    for x, y in zip(xs, ys, strict=True):
        if math.isfinite(x) and math.isfinite(y):
            out[-1].append((x, y))
        elif out[-1]:
            out.append([])
    return [s for s in out if s]


def line_chart(
    series: Sequence[Series],
    *,
    title: str,
    x_label: str,
    y_label: str,
    log_x: bool = False,
    vlines: Sequence[VLine] = (),
    zero_line: bool = True,
    x_format: Callable[[float], str] | None = None,
) -> str:
    """Render ``series`` as an inline ``<svg>`` element.

    The x range is that of the data; reference lines outside it are dropped
    rather than stretching the axis. The y range covers the finite values and,
    with ``zero_line``, zero. ``title`` becomes the SVG's ``<title>``, the
    accessible name a screen reader announces.
    """
    pts = [p for s in series for seg in _segments(s.x, s.y) for p in seg]
    if not pts:
        raise ValueError("nothing to plot: no finite points")
    if log_x and any(x <= 0 for x, _ in pts):
        raise ValueError("log_x needs positive x values")

    x_lo, x_hi = min(x for x, _ in pts), max(x for x, _ in pts)
    y_lo, y_hi = min(y for _, y in pts), max(y for _, y in pts)
    if zero_line:
        y_lo, y_hi = min(y_lo, 0.0), max(y_hi, 0.0)
    if y_hi - y_lo < 1e-12:
        pad = max(abs(y_hi), 1.0) * 0.5
        y_lo, y_hi = y_lo - pad, y_hi + pad
    if x_hi - x_lo < 1e-12 * max(abs(x_hi), 1.0):
        x_lo, x_hi = (x_lo / 2, x_hi * 2) if log_x else (x_lo - 1.0, x_hi + 1.0)

    y_ticks = linear_ticks(y_lo, y_hi)
    y_lo, y_hi = min(y_ticks[0], y_lo), max(y_ticks[-1], y_hi)
    fx: Callable[[float], float] = math.log10 if log_x else float
    if log_x:
        x_ticks = log_ticks(x_lo, x_hi)
    else:
        x_ticks = [t for t in linear_ticks(x_lo, x_hi) if x_lo - 1e-9 <= t <= x_hi + 1e-9]
    if len(x_ticks) < 2:
        x_ticks = [x_lo, x_hi]
    if x_format is None:
        x_dec = 0 if log_x else _decimals(x_ticks)

        def x_format(v: float) -> str:
            return f"{v:g}" if log_x else f"{v:.{x_dec}f}"

    plot_w = WIDTH - _LEFT - _RIGHT
    plot_h = HEIGHT - _TOP - _BOTTOM
    a, b = fx(x_lo), fx(x_hi)

    def px(v: float) -> float:
        return _LEFT + (fx(v) - a) / (b - a) * plot_w

    def py(v: float) -> float:
        return _TOP + (y_hi - v) / (y_hi - y_lo) * plot_h

    y_dec = _decimals(y_ticks)
    bottom = _TOP + plot_h

    out = [
        f'<svg class="chart" viewBox="0 0 {WIDTH} {HEIGHT}" role="img" '
        f'xmlns="http://www.w3.org/2000/svg">',
        f"<title>{html.escape(title)}</title>",
    ]
    for t in y_ticks:
        ty = _fmt(py(t))
        out.append(f'<line class="grid" x1="{_LEFT}" x2="{WIDTH - _RIGHT}" y1="{ty}" y2="{ty}"/>')
        out.append(
            f'<text x="{_LEFT - 6}" y="{ty}" text-anchor="end" dy="0.32em">{t:.{y_dec}f}</text>'
        )
    for t in x_ticks:
        tx = _fmt(px(t))
        out.append(f'<line class="grid" x1="{tx}" x2="{tx}" y1="{_TOP}" y2="{_fmt(bottom)}"/>')
        out.append(
            f'<text x="{tx}" y="{_fmt(bottom + 16)}" text-anchor="middle">'
            f"{html.escape(x_format(t))}</text>"
        )
    if zero_line:
        y0 = _fmt(py(0.0))
        out.append(f'<line class="zero" x1="{_LEFT}" x2="{WIDTH - _RIGHT}" y1="{y0}" y2="{y0}"/>')

    shown = sorted(
        (v for v in vlines if x_lo <= v.x <= x_hi and (not log_x or v.x > 0)), key=lambda v: v.x
    )
    ref_x = [px(v.x) for v in shown]
    for i, (v, rx) in enumerate(zip(shown, ref_x, strict=True)):
        # Labels point away from a close neighbour and otherwise towards the
        # middle; alternating rows keep neighbouring labels from overprinting.
        if i + 1 < len(ref_x) and ref_x[i + 1] - rx < _NEAR:
            left = True
        elif i > 0 and rx - ref_x[i - 1] < _NEAR:
            left = False
        else:
            left = rx > _LEFT + plot_w / 2
        anchor, dx = ("end", -4) if left else ("start", 4)
        out.append(
            f'<line class="ref" x1="{_fmt(rx)}" x2="{_fmt(rx)}" y1="{_TOP}" y2="{_fmt(bottom)}"/>'
        )
        ly = _TOP - 14 + 12 * (i % 2)
        out.append(
            f'<text class="ref-label" x="{_fmt(rx + dx)}" y="{ly}" text-anchor="{anchor}">'
            f"{html.escape(v.label)}</text>"
        )

    for s in series:
        for seg in _segments(s.x, s.y):
            coords = " ".join(f"{_fmt(px(x))},{_fmt(py(y))}" for x, y in seg)
            if s.line:
                out.append(f'<polyline class="series" points="{coords}"/>')
            if s.points:
                out += [
                    f'<circle class="point" cx="{_fmt(px(x))}" cy="{_fmt(py(y))}" r="3"/>'
                    for x, y in seg
                ]

    out.append(
        f'<text x="{_LEFT + plot_w / 2:.1f}" y="{HEIGHT - 6}" text-anchor="middle">'
        f"{html.escape(x_label)}</text>"
    )
    out.append(
        f'<text transform="translate(14 {_TOP + plot_h / 2:.1f}) rotate(-90)" '
        f'text-anchor="middle">{html.escape(y_label)}</text>'
    )
    out.append("</svg>")
    return "\n".join(out)
