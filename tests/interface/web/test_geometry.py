"""Mapping data onto chart coordinates.

Pure arithmetic, and the place chart bugs actually live. A wrong sign here draws a
curve upside down while every number on the page stays correct, which is a
failure nobody notices until they trust the picture.
"""

from __future__ import annotations

import itertools

import pytest

from agentic_wind_farm.interface.web.geometry import (
    CURVE_PLOT,
    CURVE_VIEW,
    Axis,
    curve_axes,
    label_placement,
    pad_range,
    polyline_points,
    series_within,
    sweep_axes,
    to_percent,
)

# --------------------------------------------------------------------------
# Axis
# --------------------------------------------------------------------------


def test_an_axis_maps_its_bounds_onto_the_ends_of_its_range() -> None:
    axis = Axis(lo=-30.0, hi=30.0, start=40.0, end=620.0)

    assert axis.to_view(-30.0) == pytest.approx(40.0)
    assert axis.to_view(30.0) == pytest.approx(620.0)
    assert axis.to_view(0.0) == pytest.approx(330.0)


def test_a_vertical_axis_is_inverted_because_svg_y_grows_downwards() -> None:
    """More power must be drawn *higher*, which means a smaller y.

    Expressed by giving the axis its bottom coordinate as ``start``, so no other
    code needs a special case.
    """
    axis = Axis(lo=2.0, hi=3.0, start=118.0, end=14.0)

    assert axis.to_view(2.0) == pytest.approx(118.0)
    assert axis.to_view(3.0) == pytest.approx(14.0)
    assert axis.to_view(3.0) < axis.to_view(2.0)


def test_an_axis_round_trips() -> None:
    axis = Axis(lo=4.0, hi=14.5, start=52.0, end=944.0)

    for value in (4.0, 7.25, 11.0, 14.5):
        assert axis.to_data(axis.to_view(value)) == pytest.approx(value)


def test_an_axis_extrapolates_outside_its_bounds() -> None:
    """The current-setting marker can sit off the padded range momentarily; it
    should be drawn off the chart rather than clamped onto the frame, which would
    claim a value it does not have."""
    axis = Axis(lo=0.0, hi=10.0, start=0.0, end=100.0)

    assert axis.to_view(-1.0) == pytest.approx(-10.0)
    assert axis.to_view(11.0) == pytest.approx(110.0)


def test_an_axis_with_no_range_is_refused() -> None:
    with pytest.raises(ValueError, match="non-zero data range"):
        Axis(lo=5.0, hi=5.0, start=0.0, end=1.0)


def test_ticks_are_evenly_spaced_and_include_both_bounds() -> None:
    axis = Axis(lo=0.0, hi=350.0, start=0.0, end=1.0)

    ticks = axis.ticks(8)

    assert ticks[0] == pytest.approx(0.0)
    assert ticks[-1] == pytest.approx(350.0)
    assert len(ticks) == 8
    gaps = [b - a for a, b in itertools.pairwise(ticks)]
    assert gaps == pytest.approx([50.0] * 7)


def test_fewer_than_two_ticks_is_refused() -> None:
    with pytest.raises(ValueError, match="at least two"):
        Axis(lo=0.0, hi=1.0, start=0.0, end=1.0).ticks(1)


# --------------------------------------------------------------------------
# Ranges
# --------------------------------------------------------------------------


def test_padding_keeps_the_extremes_off_the_frame() -> None:
    lo, hi = pad_range(2.0, 3.0, fraction=0.1)

    assert lo == pytest.approx(1.9)
    assert hi == pytest.approx(3.1)


def test_a_flat_series_still_gets_a_usable_axis() -> None:
    """A farm where yawing changes nothing produces a dead-flat curve.

    Without a floor on the span the axis would collapse and all 61 points would
    land on one pixel -- which looks like a broken chart rather than a true
    result.
    """
    lo, hi = pad_range(2.109, 2.109, minimum_span=0.01)

    assert hi > lo
    assert hi - lo == pytest.approx(0.01 * 1.24)


def test_a_range_that_only_just_spans_the_minimum_is_left_alone() -> None:
    lo, hi = pad_range(0.0, 1.0, fraction=0.0, minimum_span=0.01)

    assert (lo, hi) == pytest.approx((0.0, 1.0))


def test_a_series_range_includes_the_baseline_by_default() -> None:
    """The sweep chart plots gain *over* the aligned baseline, so zero has to be
    on the chart even when every advisor beat it."""
    lo, hi = series_within([1.2, 3.4, 2.0])

    assert lo == pytest.approx(0.0)
    assert hi == pytest.approx(3.4)


def test_a_series_range_can_exclude_zero_when_asked() -> None:
    lo, hi = series_within([1.2, 3.4], include_zero=False)

    assert (lo, hi) == pytest.approx((1.2, 3.4))


def test_an_empty_series_gets_a_harmless_range() -> None:
    """The sweep chart renders before any condition has been solved."""
    assert series_within([], include_zero=False) == (0.0, 1.0)


# --------------------------------------------------------------------------
# Formatting
# --------------------------------------------------------------------------


def test_polyline_points_are_space_separated_pairs() -> None:
    assert polyline_points([(40.0, 24.05), (49.66, 24.9)]) == "40.0,24.1 49.7,24.9"


def test_an_empty_polyline_is_an_empty_string() -> None:
    """An SVG polyline with no points draws nothing, which is what we want before
    a turbine is selected."""
    assert polyline_points([]) == ""


def test_a_view_coordinate_becomes_a_percentage_of_the_element() -> None:
    """Axis labels are HTML over the SVG, so they are positioned in the element's
    coordinates rather than the viewBox's."""
    assert to_percent(320.0, 640.0) == "50.00%"
    assert to_percent(40.0, 640.0) == "6.25%"


# --------------------------------------------------------------------------
# The power-vs-yaw chart
# --------------------------------------------------------------------------


def test_the_curve_axes_span_the_plotting_area() -> None:
    left, right, top, bottom = CURVE_PLOT
    x_axis, y_axis = curve_axes(-30.0, 30.0, 2.0, 3.0)

    assert x_axis.to_view(-30.0) == pytest.approx(left)
    assert x_axis.to_view(30.0) == pytest.approx(right)
    assert y_axis.to_view(3.0) == pytest.approx(top)
    assert y_axis.to_view(2.0) == pytest.approx(bottom)


def test_the_optimum_label_sits_to_the_right_of_its_marker_by_default() -> None:
    left, _, transform = label_placement(200.0, 60.0)

    assert transform == "translate(0,-50%)"
    assert float(left.rstrip("%")) > float(to_percent(200.0, CURVE_VIEW[0]).rstrip("%"))


def test_the_optimum_label_flips_side_near_the_right_edge() -> None:
    """Otherwise the caption for an optimum on the load limit runs off the chart,
    which is exactly the case that matters most."""
    _, _, transform = label_placement(620.0, 60.0)

    assert transform == "translate(-100%,-50%)"


def test_the_optimum_label_never_rises_above_the_plot() -> None:
    """An optimum at the very top of the range would otherwise be captioned
    outside the frame."""
    _, top, _ = label_placement(300.0, 14.0)

    assert float(top.rstrip("%")) >= 22.0 / CURVE_VIEW[1] * 100.0 - 0.01


# --------------------------------------------------------------------------
# The sweep chart
# --------------------------------------------------------------------------


def test_the_sweep_axes_span_a_full_direction_range() -> None:
    x_axis, y_axis = sweep_axes(0.0, 350.0, -1.0, 4.0)

    assert x_axis.to_view(0.0) == pytest.approx(52.0)
    assert x_axis.to_view(350.0) == pytest.approx(944.0)
    assert y_axis.to_view(4.0) < y_axis.to_view(-1.0)
