"""The power-vs-yaw curve, and how the best angle is chosen.

The curve is the panel that turns a number into an argument: it shows whether the
optimum is a sharp peak worth chasing or a plateau where the exact angle barely
matters, and how much of the range beats doing nothing at all.

The tie-break gets its own section because ties are not hypothetical here.
"""

from __future__ import annotations

import pytest

from agentic_wind_farm.application.selection import best_candidate
from agentic_wind_farm.interface.web.state import CurveState, WorkbenchState

# --------------------------------------------------------------------------
# The curve
# --------------------------------------------------------------------------


def test_the_curve_sweeps_the_whole_admissible_range(curve: CurveState) -> None:
    """Sixty-one points, one per degree, in a single batched simulator call."""
    assert curve.has_curve
    assert curve.curve_note == "61 points · farm power as this turbine yaws"
    assert len(curve.curve_points.split(" ")) == 61


def test_the_curve_is_titled_with_the_machine_it_describes(
    workbench: WorkbenchState, curve: CurveState
) -> None:
    assert curve.curve_title == "T0"

    workbench.select(1)

    assert curve.curve_title == "T1"


def test_the_curve_spans_the_plotting_area_horizontally(curve: CurveState) -> None:
    """The first point sits on the left axis and the last on the right."""
    points = curve.curve_points.split(" ")

    assert points[0].startswith("40.0,")
    assert points[-1].startswith("620.0,")


def test_the_optimum_is_marked_where_the_curve_peaks(curve: CurveState) -> None:
    """For the reference case, on the load limit and worth 2.180 MW."""
    assert curve.curve_optimum_label == "+30.0° · 2.180 MW"
    assert curve.curve_optimum_x == "620.0"


def test_the_current_setting_is_marked_separately_from_the_optimum(
    workbench: WorkbenchState, curve: CurveState
) -> None:
    """Two markers, because the gap between them is the point of the panel."""
    workbench.select(0)
    workbench.set_selected_yaw(0.0)

    assert curve.curve_current_x == "330.0"
    assert curve.curve_current_x != curve.curve_optimum_x

    workbench.set_selected_yaw(30.0)

    assert curve.curve_current_x == curve.curve_optimum_x


def test_the_baseline_rule_sits_at_the_aligned_farm_power(
    workbench: WorkbenchState, curve: CurveState
) -> None:
    """With every rotor aligned, the current marker must land on the baseline."""
    assert curve.curve_baseline_y == curve.curve_current_y


def test_the_axis_labels_bracket_the_series(curve: CurveState) -> None:
    low = float(curve.curve_power_min)
    high = float(curve.curve_power_max)

    assert low < 2.109 < high
    assert low < 2.180 < high


def test_with_nothing_selected_the_panel_says_so_and_draws_nothing(
    workbench: WorkbenchState, curve: CurveState
) -> None:
    """A chart with no series must not show markers at coordinate zero, which
    would read as a real data point at the origin."""
    workbench.turbines = []

    assert not curve.has_curve
    assert curve.curve_title == "no turbine selected"
    assert curve.curve_note == "select a turbine"
    assert curve.curve_points == ""
    assert curve.curve_marker_opacity == "0"
    assert curve.curve_power_min == "—"


def test_a_stronger_wind_rescales_the_axis_but_not_the_shape(
    workbench: WorkbenchState, curve: CurveState
) -> None:
    """Surprising but correct, and worth pinning so it is not "fixed".

    Below rated, every turbine's power scales with the cube of the wind speed and
    the wake deficit does not depend on wind speed at all. So a stronger wind
    multiplies the whole series by one constant, and an axis fitted to its own
    range normalises that away. The curve is genuinely the same shape; only the
    numbers on the axis move.
    """
    shape = curve.curve_points
    before = curve.curve_power_max

    workbench.set_wind_speed(11.0)

    assert curve.curve_points == shape
    assert curve.curve_power_max != before
    assert float(curve.curve_power_max) > float(before)


def test_turning_the_wind_does_change_the_shape(
    workbench: WorkbenchState, curve: CurveState
) -> None:
    """Direction changes the geometry, which is what the curve is actually about."""
    before = curve.curve_points

    workbench.set_wind_direction(285.0)

    assert curve.curve_points != before


def test_a_farm_with_no_wake_to_steer_gives_a_flat_curve(
    workbench: WorkbenchState, curve: CurveState
) -> None:
    """Side on to the flow, yawing can only lose power, so the best angle is zero.

    The curve should still render -- a flat line above a baseline is a real and
    useful answer -- rather than collapsing onto one pixel.
    """
    workbench.load_layout([(0.0, 0.0), (0.0, 500.0)], [0])

    assert curve.has_curve
    assert curve.curve_optimum_label.startswith("+0.0°")
    assert float(curve.curve_power_max) > float(curve.curve_power_min)


# --------------------------------------------------------------------------
# Choosing between candidates
# --------------------------------------------------------------------------


def test_a_clear_winner_is_chosen() -> None:
    assert best_candidate([1.0, 5.0, 2.0], [(0.0,), (10.0,), (20.0,)]) == 1


def test_a_tie_is_settled_towards_the_gentler_setting() -> None:
    """Same power for less structural load is not a coin toss, it is better."""
    assert best_candidate([2.0, 2.0], [(30.0,), (0.0,)]) == 1
    assert best_candidate([2.0, 2.0], [(-25.0,), (10.0,)]) == 1


def test_a_symmetric_tie_is_settled_deterministically() -> None:
    """Plus and minus thirty tie exactly when the downstream rotor is in line.

    Left to list order the answer flips on unrelated code changes -- which it did
    once already, when the deflection sign was corrected.
    """
    assert best_candidate([2.0, 2.0], [(-30.0,), (30.0,)]) == 1
    assert best_candidate([2.0, 2.0], [(30.0,), (-30.0,)]) == 0


def test_near_ties_within_a_watt_count_as_ties() -> None:
    """Two settings a watt apart on a two-megawatt farm are the same answer."""
    assert best_candidate([2_000_000.0, 1_999_999.5], [(30.0,), (5.0,)]) == 1


def test_a_difference_worth_having_is_not_treated_as_a_tie() -> None:
    assert best_candidate([2_000_000.0, 1_999_000.0], [(30.0,), (5.0,)]) == 0


def test_multi_turbine_ties_compare_total_yaw() -> None:
    """Across a farm, the gentler answer is the one asking least in total."""
    assert best_candidate([2.0, 2.0], [(20.0, 20.0), (5.0, 5.0)]) == 1


def test_choosing_between_nothing_is_an_error() -> None:
    with pytest.raises(ValueError, match="no candidates"):
        best_candidate([], [])
