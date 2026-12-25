import math
import re
import xml.etree.ElementTree as ET

import pytest

from backtest_audit._svg import (
    HEIGHT,
    WIDTH,
    Band,
    Series,
    VLine,
    bar_chart,
    line_chart,
    linear_ticks,
    log_ticks,
)

NS = {"svg": "http://www.w3.org/2000/svg"}


def _parse(svg: str) -> ET.Element:
    return ET.fromstring(svg)


def _polylines(root: ET.Element) -> list[list[tuple[float, float]]]:
    out = []
    for el in root.iterfind("svg:polyline", NS):
        pairs = el.attrib["points"].split()
        out.append([tuple(map(float, p.split(","))) for p in pairs])
    return out


@pytest.mark.parametrize(
    ("lo", "hi"), [(0.0, 50.0), (-1.3, 2.7), (0.001, 0.0042), (-250.0, -3.0), (1e6, 9.9e6)]
)
def test_linear_ticks_cover_the_range_with_round_steps(lo, hi):
    ticks = linear_ticks(lo, hi)
    assert ticks[0] <= lo and ticks[-1] >= hi
    steps = {round(b - a, 12) for a, b in zip(ticks, ticks[1:], strict=False)}
    assert len(steps) == 1
    step = steps.pop()
    mantissa = step / 10 ** math.floor(math.log10(step))
    assert any(math.isclose(mantissa, m) for m in (1, 2, 5, 10))
    assert 3 <= len(ticks) <= 10


def test_linear_ticks_do_not_accumulate_round_off():
    assert linear_ticks(0.0, 0.3) == [0.0, 0.1, 0.2, 0.3]


def test_linear_ticks_reject_an_empty_range():
    with pytest.raises(ValueError):
        linear_ticks(1.0, 1.0)


def test_log_ticks_use_decades_on_a_wide_range():
    assert log_ticks(1e5, 1e8) == [1e5, 1e6, 1e7, 1e8]
    assert log_ticks(3e4, 3e8) == [1e5, 1e6, 1e7, 1e8]


def test_log_ticks_add_2_and_5_on_a_short_range():
    assert log_ticks(1.5e6, 3e7) == [2e6, 5e6, 1e7, 2e7]
    assert log_ticks(2e6, 2e8) == [2e6, 5e6, 1e7, 2e7, 5e7, 1e8, 2e8]


def test_log_ticks_reject_non_positive_values():
    with pytest.raises(ValueError):
        log_ticks(0.0, 10.0)


def test_chart_is_well_formed_svg_with_an_accessible_title():
    svg = line_chart(
        [Series([0, 1, 2, 5], [1.2, 1.1, 0.9, 0.2])],
        title="Sharpe & cost",
        x_label="Cost (bps)",
        y_label="Sharpe",
    )
    root = _parse(svg)
    assert root.attrib["role"] == "img"
    assert root.find("svg:title", NS).text == "Sharpe & cost"
    assert "id=" not in svg and "<script" not in svg


def test_points_stay_inside_the_view_box_and_keep_their_order():
    xs = [0.0, 1.0, 2.0, 5.0, 10.0]
    ys = [1.5, 1.2, 0.8, -0.4, -2.0]
    root = _parse(line_chart([Series(xs, ys)], title="t", x_label="x", y_label="y"))
    (line,) = _polylines(root)
    assert len(line) == len(xs)
    assert all(0 <= x <= WIDTH and 0 <= y <= HEIGHT for x, y in line)
    px = [x for x, _ in line]
    py = [y for _, y in line]
    assert px == sorted(px)
    assert py == sorted(py)  # y decreases, so the screen coordinate increases


def test_zero_line_sits_between_positive_and_negative_points():
    root = _parse(line_chart([Series([0, 1], [1.0, -1.0])], title="t", x_label="x", y_label="y"))
    zero = root.find("svg:line[@class='zero']", NS)
    (line,) = _polylines(root)
    y0 = float(zero.attrib["y1"])
    assert line[0][1] < y0 < line[1][1]
    assert math.isclose(y0, (line[0][1] + line[1][1]) / 2, abs_tol=0.11)


def test_non_finite_values_split_the_curve():
    ys = [1.0, 0.5, math.nan, 0.2, -0.1, math.inf]
    root = _parse(
        line_chart([Series(range(6), ys, points=True)], title="t", x_label="x", y_label="y")
    )
    assert [len(s) for s in _polylines(root)] == [2, 2]
    assert len(root.findall("svg:circle", NS)) == 4


def test_series_can_be_drawn_as_points_only():
    curve = Series([0, 1, 2, 3], [1.0, 0.9, 0.7, 0.4])
    dots = Series([0, 3], [1.0, 0.4], points=True, line=False)
    root = _parse(line_chart([curve, dots], title="t", x_label="x", y_label="y"))
    assert len(_polylines(root)) == 1
    (line,) = _polylines(root)
    circles = [
        (float(c.attrib["cx"]), float(c.attrib["cy"])) for c in root.iterfind("svg:circle", NS)
    ]
    assert circles == [line[0], line[-1]]


def _polygons(root: ET.Element) -> list[list[tuple[float, float]]]:
    out = []
    for el in root.iterfind("svg:polygon[@class='band']", NS):
        out.append([tuple(map(float, p.split(","))) for p in el.attrib["points"].split()])
    return out


def test_band_encloses_the_curve_and_is_drawn_first():
    xs = [0.0, 1.0, 2.0, 3.0]
    ys = [1.0, 0.8, 0.5, 0.1]
    band = Band(xs, [y - 0.2 for y in ys], [y + 0.2 for y in ys])
    root = _parse(line_chart([Series(xs, ys)], bands=[band], title="t", x_label="x", y_label="y"))
    (poly,) = _polygons(root)
    (line,) = _polylines(root)
    assert len(poly) == 2 * len(xs)
    upper, lower = poly[: len(xs)], poly[len(xs) :][::-1]
    for (lx, ly), (ux, uy), (bx, by) in zip(line, upper, lower, strict=True):
        assert lx == ux == bx
        assert uy < ly < by  # screen y grows downwards
    tags = [el.tag.split("}")[1] for el in root]
    assert tags.index("polygon") < tags.index("polyline")


def test_band_extends_the_y_range_and_splits_at_non_finite_bounds():
    xs = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    lower = [0.0, 0.0, math.nan, 0.0, 0.0, 0.0, 0.0]
    upper = [5.0, 5.0, 5.0, 5.0, 5.0, math.inf, 5.0]
    root = _parse(
        line_chart(
            [Series(xs, [1.0] * 7)],
            bands=[Band(xs, upper, lower)],  # swapped bounds are put in order
            title="t",
            x_label="x",
            y_label="y",
            zero_line=False,
        )
    )
    assert [len(p) for p in _polygons(root)] == [4, 4]  # the lone last point is dropped
    labels = [float(t.text) for t in root.iterfind("svg:text[@text-anchor='end']", NS)]
    assert max(labels) >= 5.0


def test_log_axis_spaces_decades_evenly():
    xs = [1e5, 1e6, 1e7]
    root = _parse(
        line_chart([Series(xs, [1.0, 0.8, 0.1])], title="t", x_label="x", y_label="y", log_x=True)
    )
    (line,) = _polylines(root)
    assert math.isclose(line[1][0] - line[0][0], line[2][0] - line[1][0], abs_tol=0.2)


def test_log_axis_rejects_non_positive_x():
    with pytest.raises(ValueError, match="positive"):
        line_chart([Series([0, 1], [1, 2])], title="t", x_label="x", y_label="y", log_x=True)


def test_reference_lines_outside_the_data_are_dropped():
    svg = line_chart(
        [Series([0, 10], [1.0, 0.5])],
        title="t",
        x_label="x",
        y_label="y",
        vlines=[VLine(5.0, "assumed"), VLine(40.0, "break-even")],
    )
    root = _parse(svg)
    assert len(root.findall("svg:line[@class='ref']", NS)) == 1
    labels = [t.text for t in root.iterfind("svg:text[@class='ref-label']", NS)]
    assert labels == ["assumed"]


def test_close_reference_labels_point_away_from_each_other():
    svg = line_chart(
        [Series([0, 100], [1.0, -1.0])],
        title="t",
        x_label="x",
        y_label="y",
        vlines=[VLine(52.0, "b"), VLine(48.0, "a"), VLine(5.0, "c")],
    )
    labels = {
        t.text: (t.attrib["text-anchor"], t.attrib["y"])
        for t in _parse(svg).iterfind("svg:text[@class='ref-label']", NS)
    }
    assert labels["a"][0] == "end" and labels["b"][0] == "start"
    assert labels["c"][0] == "start"
    assert labels["a"][1] != labels["b"][1]


def test_labels_are_escaped():
    svg = line_chart(
        [Series([0, 1], [0.0, 1.0])],
        title="<b>",
        x_label="a < b",
        y_label="y",
        vlines=[VLine(0.5, "x & y")],
    )
    _parse(svg)
    assert "<b>" not in svg and "a &lt; b" in svg and "x &amp; y" in svg


def test_constant_series_gets_a_usable_axis():
    root = _parse(
        line_chart(
            [Series([1, 2, 3], [2.0, 2.0, 2.0])],
            title="t",
            x_label="x",
            y_label="y",
            zero_line=False,
        )
    )
    (line,) = _polylines(root)
    assert len({y for _, y in line}) == 1
    assert all(0 < y < HEIGHT for _, y in line)


def test_x_ticks_are_refined_when_the_round_step_leaves_one_inside():
    svg = line_chart([Series([0.02, 0.98], [0.0, 1.0])], title="t", x_label="x", y_label="y")
    labels = re.findall(r'text-anchor="middle">([0-9.]+)<', svg)
    assert labels == ["0.2", "0.4", "0.6", "0.8"]


def test_custom_x_format_is_used_for_tick_labels():
    svg = line_chart(
        [Series([1e6, 1e7, 1e9], [1, 0.5, 0])],
        title="t",
        x_label="Capital",
        y_label="y",
        log_x=True,
        x_format=lambda v: f"{v / 1e6:g}M",
    )
    texts = re.findall(r">(\d+M)<", svg)
    assert texts == ["1M", "10M", "100M", "1000M"]


def test_nothing_to_plot_raises():
    with pytest.raises(ValueError, match="no finite points"):
        line_chart([Series([0, 1], [math.nan, math.nan])], title="t", x_label="x", y_label="y")


def _rects(root: ET.Element) -> list[dict[str, float | str]]:
    out = []
    for r in root.iterfind("svg:rect", NS):
        d: dict[str, float | str] = {k: float(r.attrib[k]) for k in ("x", "y", "width", "height")}
        d["class"] = r.attrib["class"]
        out.append(d)
    return out


def test_bars_are_proportional_and_share_the_baseline():
    root = _parse(bar_chart([0, 1, 2, 3], [0.2, 0.4, 0.1], title="t", x_label="x", y_label="y"))
    bars = _rects(root)
    assert len(bars) == 3
    heights = [b["height"] for b in bars]
    assert math.isclose(heights[1] / heights[0], 2.0, rel_tol=1e-2)
    assert math.isclose(heights[1] / heights[2], 4.0, rel_tol=1e-2)
    bases = {round(b["y"] + b["height"], 1) for b in bars}
    zero = root.find("svg:line[@class='zero']", NS)
    assert bases == {round(float(zero.attrib["y1"]), 1)}
    assert all(0 <= b["x"] and b["x"] + b["width"] <= WIDTH for b in bars)
    assert bars[0]["x"] + bars[0]["width"] < bars[1]["x"]  # a gap between bars


def test_bar_widths_follow_the_edges():
    bars = _rects(_parse(bar_chart([0, 1, 3], [1.0, 1.0], title="t", x_label="x", y_label="y")))
    assert math.isclose(bars[1]["width"] + 1, 2 * (bars[0]["width"] + 1), rel_tol=1e-2)


def test_empty_bars_are_left_out_and_highlight_sets_the_class():
    root = _parse(
        bar_chart(
            [-2, -1, 0, 1, 2],
            [0.1, 0.0, 0.5, 0.4],
            highlight=[True, True, False, False],
            title="t",
            x_label="x",
            y_label="y",
        )
    )
    assert [b["class"] for b in _rects(root)] == ["bar alt", "bar", "bar"]


def test_bar_chart_y_format_labels_ticks():
    svg = bar_chart(
        [0, 1],
        [0.25],
        title="t",
        x_label="x",
        y_label="y",
        y_format=lambda v: f"{100 * v:g}%",
    )
    assert all(f">{p}%<" in svg for p in (0, 10, 20, 30))


@pytest.mark.parametrize(
    ("edges", "heights", "highlight"),
    [
        ([0, 1], [], None),
        ([0, 1, 2], [1.0], None),
        ([0, 2, 1], [1.0, 1.0], None),
        ([0, 1], [-1.0], None),
        ([0, 1], [math.nan], None),
        ([0, 1, 2], [1.0, 1.0], [True]),
    ],
)
def test_bar_chart_rejects_bad_input(edges, heights, highlight):
    with pytest.raises(ValueError):
        bar_chart(edges, heights, highlight=highlight, title="t", x_label="x", y_label="y")
