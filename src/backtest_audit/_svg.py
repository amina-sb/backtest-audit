"""Inline SVG line charts for the HTML report.

Just enough plotting for the report: line charts of the Sharpe ratio against
delay, cost or capital (linear or log x axis, gaps at non-finite values,
optional shaded bands between two curves) and a histogram of the CSCV logits,
with 1-2-5 ticks and dashed reference lines.
The SVG has no ids, scripts or fonts and takes its colours from the page's
CSS classes, so it follows the report's light and dark themes and several
charts can share a page.
"""

from __future__ import annotations

import html
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

__all__ = ["Band", "Series", "VLine", "bar_chart", "line_chart", "linear_ticks", "log_ticks"]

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
class Band:
    """Shaded region between two curves over the same x values, drawn under the series."""

    x: Sequence[float]
    lower: Sequence[float]
    upper: Sequence[float]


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


def _band_segments(band: Band) -> list[list[tuple[float, float, float]]]:
    """Split a band where either bound is not finite; single points are dropped."""
    out: list[list[tuple[float, float, float]]] = [[]]
    for x, lo, hi in zip(band.x, band.lower, band.upper, strict=True):
        if math.isfinite(x) and math.isfinite(lo) and math.isfinite(hi):
            out[-1].append((x, min(lo, hi), max(lo, hi)))
        elif out[-1]:
            out.append([])
    return [s for s in out if len(s) >= 2]


class _Frame:
    """Axes of one chart: maps data to pixels and draws the grid, tick labels,
    zero line, reference lines and axis titles around the plotted marks."""

    def __init__(
        self,
        x_lo: float,
        x_hi: float,
        y_lo: float,
        y_hi: float,
        *,
        log_x: bool,
        x_format: Callable[[float], str] | None,
        y_format: Callable[[float], str] | None,
    ) -> None:
        if y_hi - y_lo < 1e-12:
            pad = max(abs(y_hi), 1.0) * 0.5
            y_lo, y_hi = y_lo - pad, y_hi + pad
        if x_hi - x_lo < 1e-12 * max(abs(x_hi), 1.0):
            x_lo, x_hi = (x_lo / 2, x_hi * 2) if log_x else (x_lo - 1.0, x_hi + 1.0)
        self.y_ticks = linear_ticks(y_lo, y_hi)
        self.y_lo, self.y_hi = min(self.y_ticks[0], y_lo), max(self.y_ticks[-1], y_hi)
        self.x_lo, self.x_hi, self.log_x = x_lo, x_hi, log_x
        x_ticks: list[float] = []
        if log_x:
            x_ticks = log_ticks(x_lo, x_hi)
        else:
            # The x axis is not widened to round values, so a coarse step can
            # leave a single tick inside (0.02 to 0.98 with step 0.5); refine.
            for target in (5, 9, 15):
                x_ticks = [
                    t for t in linear_ticks(x_lo, x_hi, target) if x_lo - 1e-9 <= t <= x_hi + 1e-9
                ]
                if len(x_ticks) >= 2:
                    break
        if len(x_ticks) >= 2:
            x_dec = 0 if log_x else _decimals(x_ticks)
            default_x: Callable[[float], str] = (
                (lambda v: f"{v:g}") if log_x else (lambda v: f"{v:.{x_dec}f}")
            )
        else:
            x_ticks = [x_lo, x_hi]

            def default_x(v: float) -> str:
                return f"{v:.3g}"

        self.x_ticks = x_ticks
        self.x_format = x_format or default_x
        y_dec = _decimals(self.y_ticks)
        self.y_format = y_format or (lambda v: f"{v:.{y_dec}f}")
        self.fx: Callable[[float], float] = math.log10 if log_x else float
        self.plot_w = WIDTH - _LEFT - _RIGHT
        self.plot_h = HEIGHT - _TOP - _BOTTOM
        self.bottom = _TOP + self.plot_h

    def px(self, v: float) -> float:
        a, b = self.fx(self.x_lo), self.fx(self.x_hi)
        return _LEFT + (self.fx(v) - a) / (b - a) * self.plot_w

    def py(self, v: float) -> float:
        return _TOP + (self.y_hi - v) / (self.y_hi - self.y_lo) * self.plot_h

    def head(self, title: str, vlines: Sequence[VLine], zero_line: bool) -> list[str]:
        out = [
            f'<svg class="chart" viewBox="0 0 {WIDTH} {HEIGHT}" role="img" '
            f'xmlns="http://www.w3.org/2000/svg">',
            f"<title>{html.escape(title)}</title>",
        ]
        right, bottom = WIDTH - _RIGHT, _fmt(self.bottom)
        for t in self.y_ticks:
            ty = _fmt(self.py(t))
            out.append(f'<line class="grid" x1="{_LEFT}" x2="{right}" y1="{ty}" y2="{ty}"/>')
            out.append(
                f'<text x="{_LEFT - 6}" y="{ty}" text-anchor="end" dy="0.32em">'
                f"{html.escape(self.y_format(t))}</text>"
            )
        for t in self.x_ticks:
            tx = _fmt(self.px(t))
            out.append(f'<line class="grid" x1="{tx}" x2="{tx}" y1="{_TOP}" y2="{bottom}"/>')
            out.append(
                f'<text x="{tx}" y="{_fmt(self.bottom + 16)}" text-anchor="middle">'
                f"{html.escape(self.x_format(t))}</text>"
            )
        if zero_line:
            y0 = _fmt(self.py(0.0))
            out.append(f'<line class="zero" x1="{_LEFT}" x2="{right}" y1="{y0}" y2="{y0}"/>')

        shown = sorted(
            (v for v in vlines if self.x_lo <= v.x <= self.x_hi and (not self.log_x or v.x > 0)),
            key=lambda v: v.x,
        )
        ref_x = [self.px(v.x) for v in shown]
        for i, (v, rx) in enumerate(zip(shown, ref_x, strict=True)):
            # Labels point away from a close neighbour and otherwise towards the
            # middle; alternating rows keep neighbouring labels from overprinting.
            if i + 1 < len(ref_x) and ref_x[i + 1] - rx < _NEAR:
                left = True
            elif i > 0 and rx - ref_x[i - 1] < _NEAR:
                left = False
            else:
                left = rx > _LEFT + self.plot_w / 2
            anchor, dx = ("end", -4) if left else ("start", 4)
            out.append(
                f'<line class="ref" x1="{_fmt(rx)}" x2="{_fmt(rx)}" y1="{_TOP}" y2="{bottom}"/>'
            )
            ly = _TOP - 14 + 12 * (i % 2)
            out.append(
                f'<text class="ref-label" x="{_fmt(rx + dx)}" y="{ly}" text-anchor="{anchor}">'
                f"{html.escape(v.label)}</text>"
            )
        return out

    def tail(self, x_label: str, y_label: str) -> list[str]:
        return [
            f'<text x="{_LEFT + self.plot_w / 2:.1f}" y="{HEIGHT - 6}" text-anchor="middle">'
            f"{html.escape(x_label)}</text>",
            f'<text transform="translate(14 {_TOP + self.plot_h / 2:.1f}) rotate(-90)" '
            f'text-anchor="middle">{html.escape(y_label)}</text>',
            "</svg>",
        ]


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
    bands: Sequence[Band] = (),
) -> str:
    """Render ``series`` as an inline ``<svg>`` element.

    The x range is that of the data; reference lines outside it are dropped
    rather than stretching the axis. The y range covers the finite values of
    the series and bands and, with ``zero_line``, zero. A band is split where
    either bound is not finite, like a series. ``title`` becomes the SVG's
    ``<title>``, the accessible name a screen reader announces.
    """
    band_segs = [_band_segments(b) for b in bands]
    pts = [p for s in series for seg in _segments(s.x, s.y) for p in seg]
    pts += [(x, y) for segs in band_segs for bs in segs for x, lo, hi in bs for y in (lo, hi)]
    if not pts:
        raise ValueError("nothing to plot: no finite points")
    if log_x and any(x <= 0 for x, _ in pts):
        raise ValueError("log_x needs positive x values")

    y_lo, y_hi = min(y for _, y in pts), max(y for _, y in pts)
    if zero_line:
        y_lo, y_hi = min(y_lo, 0.0), max(y_hi, 0.0)
    frame = _Frame(
        min(x for x, _ in pts),
        max(x for x, _ in pts),
        y_lo,
        y_hi,
        log_x=log_x,
        x_format=x_format,
        y_format=None,
    )
    px, py = frame.px, frame.py
    out = frame.head(title, vlines, zero_line)
    for segs in band_segs:
        for bseg in segs:
            edge = [(x, hi) for x, _, hi in bseg] + [(x, lo) for x, lo, _ in reversed(bseg)]
            coords = " ".join(f"{_fmt(px(x))},{_fmt(py(y))}" for x, y in edge)
            out.append(f'<polygon class="band" points="{coords}"/>')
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
    out += frame.tail(x_label, y_label)
    return "\n".join(out)


def bar_chart(
    edges: Sequence[float],
    heights: Sequence[float],
    *,
    title: str,
    x_label: str,
    y_label: str,
    highlight: Sequence[bool] | None = None,
    vlines: Sequence[VLine] = (),
    x_format: Callable[[float], str] | None = None,
    y_format: Callable[[float], str] | None = None,
) -> str:
    """Render a histogram: bar ``i`` spans ``edges[i]`` to ``edges[i + 1]``.

    ``highlight`` marks bars drawn in the alternate colour (CSS class
    ``bar alt``). Empty bars are left out; the y axis starts at zero.
    """
    if len(heights) == 0 or len(edges) != len(heights) + 1:
        raise ValueError("need len(edges) == len(heights) + 1 >= 2")
    if any(b <= a for a, b in zip(edges, edges[1:], strict=False)):
        raise ValueError("edges must be strictly increasing")
    if not all(math.isfinite(h) and h >= 0 for h in heights):
        raise ValueError("heights must be finite and non-negative")
    alt = list(highlight) if highlight is not None else [False] * len(heights)
    if len(alt) != len(heights):
        raise ValueError("highlight must have one flag per bar")

    frame = _Frame(
        edges[0],
        edges[-1],
        0.0,
        max(heights),
        log_x=False,
        x_format=x_format,
        y_format=y_format,
    )
    out = frame.head(title, vlines, zero_line=True)
    y0 = frame.py(0.0)
    for a, b, h, hl in zip(edges, edges[1:], heights, alt, strict=False):
        if h <= 0:
            continue
        x0, x1, top = frame.px(a) + 0.5, frame.px(b) - 0.5, frame.py(h)
        cls = "bar alt" if hl else "bar"
        out.append(
            f'<rect class="{cls}" x="{_fmt(x0)}" y="{_fmt(top)}" '
            f'width="{_fmt(max(x1 - x0, 0.5))}" height="{_fmt(y0 - top)}"/>'
        )
    out += frame.tail(x_label, y_label)
    return "\n".join(out)
