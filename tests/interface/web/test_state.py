"""Workbench state: the handlers, and the numbers the panels read.

The panels themselves are barely testable without a browser, which is why they
contain no arithmetic. Everything worth checking is here: that a handler leaves
the state consistent, and that the derived vars say what the design says they
should.
"""

from __future__ import annotations

import pytest

from agentic_wind_farm.interface.web.state import (
    SummaryState,
    TableState,
    WorkbenchState,
)

# --------------------------------------------------------------------------
# The shared evaluation
# --------------------------------------------------------------------------


def test_the_default_farm_is_the_validation_case(workbench: WorkbenchState) -> None:
    """Opening the app should show figures that can be checked against FLORIS."""
    snapshot = workbench._snapshot

    assert snapshot.farm_mw == pytest.approx(2.109, abs=0.001)
    assert snapshot.rows[0].power_mw == pytest.approx(1.754, abs=0.001)
    assert snapshot.rows[1].loss_fraction == pytest.approx(0.798, abs=0.001)
    assert snapshot.gain_percent == pytest.approx(0.0)


def test_the_snapshot_is_a_backend_var_and_never_leaves_the_server() -> None:
    """It carries the whole farm; sending it would be pure waste.

    Panels expose small formatted strings derived from it instead.
    """
    assert WorkbenchState.computed_vars["_snapshot"]._backend


def test_a_handler_sees_its_own_write_reflected_in_derived_vars(
    workbench: WorkbenchState, summary: SummaryState
) -> None:
    """The regression test for how Reflex invalidates cached computed vars.

    Writing a base var clears the dependent caches immediately, not when the
    delta is built, so a handler can write and then read a derived value in the
    same call. The design leans on this; if it ever stopped holding, every panel
    would quietly render one interaction behind.
    """

    before = summary.farm_power
    workbench.set_wind_speed(12.0)

    assert summary.farm_power != before
    assert float(summary.farm_power) == pytest.approx(workbench._snapshot.farm_mw, abs=0.001)


def test_an_empty_farm_produces_zeroes_rather_than_an_error(
    workbench: WorkbenchState,
) -> None:
    """The domain refuses a layout with no turbines, so state must not build one."""
    workbench.turbines = []

    snapshot = workbench._snapshot

    assert snapshot.is_empty
    assert snapshot.farm_mw == 0.0
    assert not workbench.has_turbines


def test_zero_turbulence_is_clamped_rather_than_rejected(
    workbench: WorkbenchState,
) -> None:
    """The slider starts at zero; the domain requires strictly positive.

    Nudging by a thousandth is a better answer than refusing to render.
    """
    workbench.set_turbulence(0.0)

    assert workbench.turbulence == 0.0
    assert workbench._snapshot.farm_mw > 0.0


# --------------------------------------------------------------------------
# Handlers
# --------------------------------------------------------------------------


def test_placing_a_turbine_selects_it(workbench: WorkbenchState) -> None:
    workbench.add_turbine(1000.0, 250.0)

    assert workbench.turbine_count == 3
    assert workbench.selected is not None
    assert (workbench.selected.x, workbench.selected.y) == (1000.0, 250.0)


def test_the_sixteenth_turbine_is_the_last_one_accepted(
    workbench: WorkbenchState,
) -> None:
    """The design's ceiling. Past it the canvas labels collide."""
    for i in range(20):
        workbench.add_turbine(float(i) * 400.0, 0.0)

    assert workbench.turbine_count == 16


def test_deleting_the_selection_moves_it_rather_than_leaving_it_dangling(
    workbench: WorkbenchState,
) -> None:
    workbench.select(0)
    workbench.delete_selected()

    assert workbench.turbine_count == 1
    assert workbench.selected is not None
    assert workbench.selected.id == 1


def test_deleting_the_last_turbine_clears_the_selection(
    workbench: WorkbenchState,
) -> None:
    workbench.select(0)
    workbench.delete_selected()
    workbench.delete_selected()

    assert workbench.turbine_count == 0
    assert workbench.selected is None


def test_deleting_a_turbine_drops_it_from_the_adjustable_set(
    workbench: WorkbenchState,
) -> None:
    """Ids are what make this possible; indices would silently point elsewhere."""
    workbench.adjustable_ids = [0, 1]
    workbench.select(0)

    workbench.delete_selected()

    assert workbench.adjustable_ids == [1]


def test_yaw_is_clamped_to_the_structural_limit(workbench: WorkbenchState) -> None:
    workbench.select(0)

    workbench.set_selected_yaw(85.0)
    assert workbench.selected is not None
    assert workbench.selected.yaw == 30.0

    workbench.set_selected_yaw(-85.0)
    assert workbench.selected is not None
    assert workbench.selected.yaw == -30.0


def test_resetting_yaw_returns_the_farm_to_its_baseline(
    workbench: WorkbenchState,
) -> None:
    workbench.select(0)
    workbench.set_selected_yaw(30.0)
    assert workbench._snapshot.gain_percent != pytest.approx(0.0)

    workbench.reset_selected_yaw()

    assert workbench._snapshot.gain_percent == pytest.approx(0.0)


def test_wind_direction_wraps_rather_than_running_out_of_range(
    workbench: WorkbenchState,
) -> None:
    """The domain requires 0 <= direction < 360, and the dial turns freely."""
    workbench.set_wind_direction(365.0)
    assert workbench.wind_direction == pytest.approx(5.0)

    workbench.set_wind_direction(270.0)
    workbench.nudge_wind_direction(-275.0)
    assert workbench.wind_direction == pytest.approx(355.0)


def test_loading_a_layout_replaces_the_farm_and_its_adjustable_set(
    workbench: WorkbenchState,
) -> None:
    """Presets pass positions in the new list, since the ids do not exist yet."""
    workbench.load_layout([(0.0, 0.0), (500.0, 0.0), (1000.0, 0.0)], [0, 2])

    assert workbench.turbine_count == 3
    assert len({t.id for t in workbench.turbines}) == 3
    assert workbench.adjustable_ids == [
        workbench.turbines[0].id,
        workbench.turbines[2].id,
    ]


def test_ids_are_never_reused_after_a_deletion(workbench: WorkbenchState) -> None:
    """A recycled id would silently reattach a stale selection to a new machine."""
    workbench.add_turbine(1000.0, 0.0)
    new_id = workbench.turbines[-1].id
    workbench.select(new_id)
    workbench.delete_selected()
    workbench.add_turbine(1500.0, 0.0)

    assert workbench.turbines[-1].id != new_id


# --------------------------------------------------------------------------
# Farm summary
# --------------------------------------------------------------------------


def test_the_summary_describes_an_unsteered_farm_as_unchanged(
    summary: SummaryState,
) -> None:
    assert summary.farm_power == "2.109"
    assert summary.gain_word == "unchanged"
    assert summary.gain_percent_text == "+0.00%"
    assert summary.farm_loss == "39.9%"
    assert summary.clean_total == "3.509 MW"


def test_the_summary_calls_a_real_gain_an_improvement(
    workbench: WorkbenchState, summary: SummaryState
) -> None:
    workbench.select(0)

    workbench.set_selected_yaw(30.0)

    assert summary.gain_word == "improved"
    assert summary.gain_percent_text == "+3.37%"
    assert summary.gain_detail == (
        "+0.071 MW against the aligned baseline of 2.109 MW"
    )


def test_the_summary_calls_a_losing_setting_worse(
    workbench: WorkbenchState, summary: SummaryState
) -> None:
    """Yawing the *downstream* rotor costs power and recovers nothing."""
    workbench.select(1)

    workbench.set_selected_yaw(30.0)

    assert summary.gain_word == "worse"
    assert summary.gain_percent_text.startswith("−")


def test_the_waked_bars_rank_the_deepest_loss_first(summary: SummaryState) -> None:
    bars = summary.waked_bars

    assert [bar["name"] for bar in bars] == ["T1", "T0"]
    assert bars[0]["loss"] == "79.8%"
    assert bars[0]["width"] == "79.8%"


def test_a_farm_with_nothing_downstream_says_so(
    workbench: WorkbenchState, summary: SummaryState
) -> None:
    """Side on to the flow there is no wake to move, and the design explains it
    rather than offering an angle that can only lose power."""

    workbench.load_layout([(0.0, 0.0), (0.0, 500.0)], [0])

    assert summary.nothing_is_waked


def test_an_empty_farm_is_not_described_as_unwaked(
    workbench: WorkbenchState, summary: SummaryState
) -> None:
    """"Nothing is waked" is a statement about the wind, not about an empty page."""

    workbench.turbines = []

    assert not summary.nothing_is_waked


# --------------------------------------------------------------------------
# Results table
# --------------------------------------------------------------------------


def test_the_table_reports_positions_in_rotor_diameters(table: TableState) -> None:
    """The design measures spacing in D, because that is what wake behaviour
    scales with -- 500 m means nothing without the rotor size."""
    rows = table.rows

    assert rows[0]["x"] == "0.00"
    assert rows[1]["x"] == "3.97"


def test_the_table_starts_in_turbine_order(table: TableState) -> None:
    assert [row["name"] for row in table.rows] == ["T0", "T1"]


def test_sorting_by_power_puts_the_strongest_first(table: TableState) -> None:
    """Power and wake loss open descending: the interesting end is the top."""
    table.sort_by("power")

    assert [row["name"] for row in table.rows] == ["T0", "T1"]
    assert table.sort_descending


def test_sorting_the_same_column_twice_reverses_it(table: TableState) -> None:
    table.sort_by("power")
    table.sort_by("power")

    assert [row["name"] for row in table.rows] == ["T1", "T0"]


def test_sorting_by_position_opens_ascending(table: TableState) -> None:
    table.sort_by("x")

    assert not table.sort_descending


def test_a_yaw_on_the_limit_is_flagged_and_a_zero_yaw_is_muted(
    workbench: WorkbenchState, table: TableState
) -> None:
    """The colour is the whole signal: an angle on the bound is not an optimum,
    it is a search that ran out of room."""
    workbench.select(0)

    workbench.set_selected_yaw(30.0)
    at_bound, aligned = table.rows

    assert at_bound["yaw"] == "+30.0°"
    assert at_bound["yaw_colour"] == "var(--stat-warn)"
    assert aligned["yaw_colour"] == "var(--ink-3)"


def test_an_interior_yaw_is_neither_flagged_nor_muted(
    workbench: WorkbenchState, table: TableState
) -> None:
    workbench.select(0)

    workbench.set_selected_yaw(15.0)

    assert table.rows[0]["yaw_colour"] == "var(--steer)"


def test_the_delta_column_colours_a_gain_and_a_cost_differently(
    workbench: WorkbenchState, table: TableState
) -> None:
    """Steering trades one machine's output for another's; the table has to show
    both sides or the mechanism is invisible."""
    workbench.select(0)

    workbench.set_selected_yaw(30.0)
    upstream, downstream = table.rows

    assert upstream["delta"].startswith("−")
    assert upstream["delta_colour"] == "var(--stat-crit)"
    assert downstream["delta"].startswith("+")
    assert downstream["delta_colour"] == "var(--stat-good)"


def test_an_unchanged_turbine_has_a_muted_delta(table: TableState) -> None:
    assert table.rows[0]["delta"] == "+0.000"
    assert table.rows[0]["delta_colour"] == "var(--ink-3)"


def test_the_selected_row_is_highlighted(
    workbench: WorkbenchState, table: TableState
) -> None:

    workbench.select(1)
    aligned, selected = table.rows

    assert selected["row_background"] == "var(--steer-wash)"
    assert selected["name_colour"] == "var(--steer)"
    assert aligned["row_background"] == "transparent"


def test_the_wake_loss_column_excludes_the_cost_of_yawing(
    workbench: WorkbenchState, table: TableState
) -> None:
    """A yawed rotor in clean air has lost power, but not to a wake.

    Folding the yaw penalty into "wake loss" would make steering look like it
    was creating the very loss it exists to reduce.
    """
    workbench.select(0)

    workbench.set_selected_yaw(30.0)
    upstream = table.rows[0]

    assert upstream["loss"] == "0.0%"
    assert upstream["delta"].startswith("−")


# --------------------------------------------------------------------------
# Header
# --------------------------------------------------------------------------


def test_the_header_states_the_conditions_every_figure_depends_on(
    workbench: WorkbenchState,
) -> None:
    assert workbench.conditions_summary == "8.0 m/s · 270.0° · TI 0.060 · 2 turbines"
