"""The left rail: the conditions captions and the selected-turbine readout.

Most of what these panels do is turn a number into a sentence, and the sentences
carry real information -- which side of cut-in a wind speed is, which way the
wakes will point, whether a yaw angle has run into the load limit. Getting one
of them backwards would be worse than showing nothing, so they are tested.
"""

from __future__ import annotations

import pytest

from agentic_wind_farm.interface.web.state import (
    ConditionsState,
    SelectionState,
    WorkbenchState,
)

# --------------------------------------------------------------------------
# Conditions
# --------------------------------------------------------------------------


def test_the_labels_state_their_units(conditions_panel: ConditionsState) -> None:
    assert conditions_panel.wind_speed_label == "8.0 m/s"
    assert conditions_panel.wind_direction_label == "270.0°"


def test_turbulence_is_shown_both_ways_because_it_is_misread(
    conditions_panel: ConditionsState,
) -> None:
    """A turbulence intensity of 0.06 is six per cent, not sixty.

    The design shows the fraction and the percentage together, and captions the
    control, precisely because this is read wrong.
    """
    assert conditions_panel.turbulence_label == "0.060 (6.0%)"


def test_the_direction_prose_says_where_the_wind_goes_as_well_as_where_it_starts(
    conditions_panel: ConditionsState,
) -> None:
    """The convention is the classic trap: a bearing names where wind comes FROM.

    Saying both halves removes any doubt about which way the wakes stretch.
    """
    assert conditions_panel.wind_direction_prose == "Wind from the west, blowing east."


@pytest.mark.parametrize(
    ("direction", "expected"),
    [
        (0.0, "Wind from the north, blowing south."),
        (90.0, "Wind from the east, blowing west."),
        (180.0, "Wind from the south, blowing north."),
        (315.0, "Wind from the north-west, blowing south-east."),
    ],
)
def test_the_direction_prose_tracks_the_dial(
    workbench: WorkbenchState,
    conditions_panel: ConditionsState,
    direction: float,
    expected: str,
) -> None:
    workbench.set_wind_direction(direction)

    assert conditions_panel.wind_direction_prose == expected


def test_the_operating_note_places_the_wind_speed_in_the_power_curve(
    conditions_panel: ConditionsState,
) -> None:
    assert conditions_panel.operating_note == "cut-in 3 · rated 11.4 · cut-out 25 m/s"
    assert conditions_panel.operating_colour == "var(--ink-3)"


def test_a_wind_below_cut_in_is_called_out(
    workbench: WorkbenchState, conditions_panel: ConditionsState
) -> None:
    """Otherwise a farm producing nothing looks like a broken model."""
    workbench.set_wind_speed(2.0)

    assert "below cut-in" in conditions_panel.operating_note
    assert conditions_panel.operating_colour == "var(--stat-crit)"


def test_a_wind_above_cut_out_is_called_out(
    workbench: WorkbenchState, conditions_panel: ConditionsState
) -> None:
    workbench.set_wind_speed(27.0)

    assert "above cut-out" in conditions_panel.operating_note
    assert conditions_panel.operating_colour == "var(--stat-crit)"


# --------------------------------------------------------------------------
# Uncontrolled sliders and the epoch counter
# --------------------------------------------------------------------------


def test_a_sliders_own_change_does_not_remount_it(workbench: WorkbenchState) -> None:
    """The epoch is in the input's React key, so bumping it resets the thumb.

    Doing that on every change would fight the drag, so a slider moving itself
    must leave the epoch alone.
    """
    before = workbench.control_epoch

    workbench.set_wind_speed(12.0)
    workbench.set_wind_direction(200.0)
    workbench.set_turbulence(0.1)
    workbench.set_selected_yaw(10.0)

    assert workbench.control_epoch == before


@pytest.mark.parametrize(
    "act",
    [
        lambda s: s.nudge_wind_direction(5.0),
        lambda s: s.commit_wind_direction(123.0),
        lambda s: s.reset_selected_yaw(),
        lambda s: s.load_layout([(0.0, 0.0)], [0]),
        lambda s: s.nudge_selected_yaw("ArrowRight", {"shift_key": False}),
    ],
)
def test_anything_else_moving_a_value_does_remount_the_slider(
    workbench: WorkbenchState, act
) -> None:
    """A preset, a button or the dial must drag the thumb along with it."""
    before = workbench.control_epoch

    act(workbench)

    assert workbench.control_epoch > before


# --------------------------------------------------------------------------
# Arrow-key nudging
# --------------------------------------------------------------------------


def test_arrow_keys_nudge_the_selected_rotor(workbench: WorkbenchState) -> None:
    workbench.select(0)

    workbench.nudge_selected_yaw("ArrowRight", {"shift_key": False})
    assert workbench.selected is not None
    assert workbench.selected.yaw == pytest.approx(0.5)

    workbench.nudge_selected_yaw("ArrowLeft", {"shift_key": False})
    assert workbench.selected is not None
    assert workbench.selected.yaw == pytest.approx(0.0)


def test_shift_makes_the_nudge_ten_times_coarser(workbench: WorkbenchState) -> None:
    workbench.select(0)

    workbench.nudge_selected_yaw("ArrowRight", {"shift_key": True})

    assert workbench.selected is not None
    assert workbench.selected.yaw == pytest.approx(5.0)


def test_nudging_stops_at_the_load_limit(workbench: WorkbenchState) -> None:
    workbench.select(0)
    workbench.set_selected_yaw(30.0)

    workbench.nudge_selected_yaw("ArrowRight", {"shift_key": True})

    assert workbench.selected is not None
    assert workbench.selected.yaw == 30.0


def test_other_keys_are_ignored(workbench: WorkbenchState) -> None:
    """The listener is on the window, so it sees every keystroke on the page."""
    workbench.select(0)

    for key in ("a", "Enter", "ArrowUp", "ArrowDown", "Escape", " "):
        workbench.nudge_selected_yaw(key, {"shift_key": False})

    assert workbench.selected is not None
    assert workbench.selected.yaw == 0.0


def test_nudging_with_nothing_selected_is_harmless(workbench: WorkbenchState) -> None:
    workbench.turbines = []

    workbench.nudge_selected_yaw("ArrowRight", {"shift_key": False})

    assert workbench.turbines == []


# --------------------------------------------------------------------------
# Selected turbine
# --------------------------------------------------------------------------


def test_the_card_reports_the_selected_machine(selection: SelectionState) -> None:
    assert selection.has_selection
    assert selection.selected_name == "T0"
    assert selection.selected_position == "0.00, 0.00 D"
    assert selection.selected_yaw_label == "+0.0°"
    assert selection.selected_power == "1.754 MW"
    assert selection.selected_loss == "0.0%"


def test_selecting_a_different_machine_moves_the_whole_card(
    workbench: WorkbenchState, selection: SelectionState
) -> None:
    workbench.select(1)

    assert selection.selected_name == "T1"
    assert selection.selected_position == "3.97, 0.00 D"
    assert selection.selected_power == "0.355 MW"
    assert selection.selected_loss == "79.8%"


def test_an_angle_on_the_limit_is_flagged_in_words_and_in_colour(
    workbench: WorkbenchState, selection: SelectionState
) -> None:
    """A search that stopped at the bound has not found an optimum, and the card
    has to say so rather than presenting the number as an answer."""
    workbench.select(0)

    workbench.set_selected_yaw(30.0)

    assert selection.selected_at_bound
    assert selection.selected_bound_note == "at the ±30° load limit"
    assert selection.selected_yaw_colour == "var(--stat-warn)"


def test_an_interior_angle_carries_no_warning(
    workbench: WorkbenchState, selection: SelectionState
) -> None:
    workbench.select(0)

    workbench.set_selected_yaw(12.5)

    assert not selection.selected_at_bound
    assert selection.selected_bound_note == ""
    assert selection.selected_yaw_colour == "var(--ink)"


def test_the_negative_bound_is_flagged_too(
    workbench: WorkbenchState, selection: SelectionState
) -> None:
    workbench.select(0)

    workbench.set_selected_yaw(-30.0)

    assert selection.selected_at_bound
    assert selection.selected_yaw_label == "−30.0°"


def test_with_nothing_selected_the_card_offers_no_control(
    workbench: WorkbenchState, selection: SelectionState
) -> None:
    """A slider with no target would silently apply to nothing."""
    workbench.turbines = []

    assert not selection.has_selection
    assert selection.selected_name == ""
    assert selection.selected_power == ""
    assert selection.selected_yaw == 0.0
