"""The sweep: advisor performance across a range of conditions.

One reading is an anecdote. This is where the project's question gets an answer
with a shape -- which conditions steering is worth doing at, and whether the
model's shortfall is steady or concentrated.

The runner is tested as a generator; the panel is tested through its derived vars.
The async loop between them forwards progress and is not interesting.
"""

from __future__ import annotations

import pytest

from agentic_wind_farm.domain.models import AtmosphericConditions, FarmLayout
from agentic_wind_farm.infrastructure.analytic_simulator import AnalyticWakeSimulator
from agentic_wind_farm.interface.web.state import SweepState, WorkbenchState
from agentic_wind_farm.interface.web.sweep import (
    SweepAxis,
    axis_values,
    finding,
    run_sweep,
)


@pytest.fixture
def analytic() -> AnalyticWakeSimulator:
    return AnalyticWakeSimulator()


def _solve(sweep: SweepState) -> None:
    """Do what the background handler does, without the locking."""
    plan = sweep._sweep_plan()
    steps = list(plan())
    sweep.points = list(steps[-1].points)
    sweep.progress = steps[-1].fraction


# --------------------------------------------------------------------------
# The ranges
# --------------------------------------------------------------------------


def test_the_direction_axis_covers_the_whole_compass() -> None:
    values = axis_values(SweepAxis.DIRECTION)

    assert len(values) == 36
    assert values[0] == 0.0
    assert values[-1] == 350.0


def test_the_speed_axis_spans_cut_in_to_past_rated() -> None:
    """Below 4 m/s there is almost nothing to steer; past rated the machines are
    already making everything they can, so steering stops paying."""
    values = axis_values(SweepAxis.SPEED)

    assert len(values) == 22
    assert values[0] == 4.0
    assert values[-1] == 14.5


# --------------------------------------------------------------------------
# The runner
# --------------------------------------------------------------------------


def test_it_solves_every_condition(
    analytic, layout: FarmLayout, conditions: AtmosphericConditions
) -> None:
    steps = list(run_sweep(analytic, layout, conditions, SweepAxis.DIRECTION, [0]))

    assert len(steps) == 36
    assert steps[-1].finished
    assert steps[-1].fraction == pytest.approx(1.0)


def test_the_series_grows_one_condition_at_a_time(
    analytic, layout: FarmLayout, conditions: AtmosphericConditions
) -> None:
    """So the chart fills in visibly, and a cancelled sweep leaves a real series
    rather than nothing."""
    steps = list(run_sweep(analytic, layout, conditions, SweepAxis.DIRECTION, [0]))

    assert [len(step.points) for step in steps] == list(range(1, 37))


def test_each_point_carries_all_three_solutions(
    analytic, layout: FarmLayout, conditions: AtmosphericConditions
) -> None:
    point = list(run_sweep(analytic, layout, conditions, SweepAxis.SPEED, [0]))[-1].points[0]

    assert point.baseline_mw > 0.0
    assert point.reference_mw >= point.baseline_mw
    assert point.advisor_mw > 0.0


def test_the_reference_never_loses_to_doing_nothing(
    analytic, layout: FarmLayout, conditions: AtmosphericConditions
) -> None:
    """Aligned is in serial refine's grid, so the reference can only match or beat
    it. A reference that came out behind the baseline would be unusable."""
    points = list(run_sweep(analytic, layout, conditions, SweepAxis.DIRECTION, [0]))[-1].points

    assert all(point.reference_gain_percent >= -0.01 for point in points)


def test_the_sweep_reproduces_the_workbench_at_the_reference_direction(
    analytic, layout: FarmLayout, conditions: AtmosphericConditions
) -> None:
    """A point on this chart and a run on the other screen must be the same
    measurement, or the two screens are telling different stories."""
    points = list(run_sweep(analytic, layout, conditions, SweepAxis.DIRECTION, [0]))[-1].points
    westerly = next(point for point in points if point.value == 270.0)

    assert westerly.baseline_mw == pytest.approx(2.109, abs=0.001)
    assert westerly.reference_mw == pytest.approx(2.180, abs=0.001)
    assert westerly.advisor_mw == pytest.approx(2.173, abs=0.001)


def test_a_direction_with_nothing_waked_reports_no_captured_share(
    analytic, layout: FarmLayout, conditions: AtmosphericConditions
) -> None:
    """Not zero. A direction where steering cannot help is not one where the model
    failed, and averaging those in would say more about the arithmetic."""
    points = list(run_sweep(analytic, layout, conditions, SweepAxis.DIRECTION, [0]))[-1].points
    crosswind = next(point for point in points if point.value == 0.0)

    assert crosswind.reference_gain_percent == pytest.approx(0.0, abs=0.01)
    assert crosswind.captured_fraction is None


def test_the_sweep_can_be_cancelled_part_way(
    analytic, layout: FarmLayout, conditions: AtmosphericConditions
) -> None:
    calls = {"n": 0}

    def should_cancel() -> bool:
        calls["n"] += 1
        return calls["n"] > 5

    steps = list(
        run_sweep(
            analytic, layout, conditions, SweepAxis.DIRECTION, [0], should_cancel=should_cancel
        )
    )

    assert len(steps) == 5
    assert not steps[-1].finished
    assert len(steps[-1].points) == 5


# --------------------------------------------------------------------------
# The finding
# --------------------------------------------------------------------------


def test_the_finding_names_where_steering_pays_and_how_much_is_found(
    analytic, layout: FarmLayout, conditions: AtmosphericConditions
) -> None:
    """The two things a sweep is for, in one sentence a reader can quote."""
    points = list(run_sweep(analytic, layout, conditions, SweepAxis.DIRECTION, [0]))[-1].points

    sentence = finding(points, SweepAxis.DIRECTION)

    assert "Steering pays most at 280.0°" in sentence
    assert "serial refine recovers +4.26%" in sentence
    assert "36 conditions" in sentence
    assert "captures a mean" in sentence


def test_the_mean_ignores_conditions_with_nothing_available(
    analytic, layout: FarmLayout, conditions: AtmosphericConditions
) -> None:
    """Most directions offer nothing for a two-turbine row. Counting those as zero
    per cent captured would drown the result in arithmetic artefacts."""
    points = list(run_sweep(analytic, layout, conditions, SweepAxis.DIRECTION, [0]))[-1].points
    scored = [p for p in points if p.captured_fraction is not None]

    sentence = finding(points, SweepAxis.DIRECTION)
    expected = sum(p.captured_fraction for p in scored) / len(scored) * 100.0

    assert len(scored) < len(points)
    assert f"{expected:.1f}%" in sentence


def test_a_sweep_with_nothing_to_steer_says_so_plainly(
    analytic, conditions: AtmosphericConditions
) -> None:
    """Two rotors side by side are never in line, at any direction."""
    close_pair = FarmLayout(x=(0.0, 200.0), y=(0.0, 200.0))
    points = [
        p
        for p in list(run_sweep(analytic, close_pair, conditions, SweepAxis.DIRECTION, [0]))[-1].points
        if p.captured_fraction is None
    ]

    assert "Nothing to steer for" in finding(points, SweepAxis.DIRECTION)


def test_an_unrun_sweep_has_no_finding() -> None:
    assert finding([], SweepAxis.DIRECTION) == ""


# --------------------------------------------------------------------------
# The panel
# --------------------------------------------------------------------------


def test_the_rail_states_what_varies_and_what_is_held(sweep: SweepState) -> None:
    """Both define the result: a gain curve at 8 m/s is a different object from the
    same curve at 12 m/s."""
    assert sweep.range_label == "0 – 350°"
    assert sweep.steps_label == "36 × 10°"
    assert sweep.held_fixed_label == "8.0 m/s · TI 0.060"
    assert sweep.axis_caption == "wind direction (degrees the wind comes FROM)"


def test_switching_axis_changes_the_whole_setup(sweep: SweepState) -> None:
    sweep.choose_axis("speed")

    assert not sweep.is_direction
    assert sweep.range_label == "4.0 – 14.5 m/s"
    assert sweep.steps_label == "22 × 0.5 m/s"
    assert sweep.held_fixed_label == "270.0° · TI 0.060"
    assert sweep.column_label == "Speed"


def test_switching_axis_discards_the_series(sweep: SweepState) -> None:
    """It answered a different question."""
    _solve(sweep)
    assert sweep.has_points

    sweep.choose_axis("speed")

    assert not sweep.has_points
    assert sweep.progress == 0.0


def test_an_unrun_sweep_draws_nothing(sweep: SweepState) -> None:
    """Empty series rather than markers at the origin, which would read as data."""
    assert not sweep.has_points
    assert sweep.reference_points == ""
    assert sweep.advisor_points == ""
    assert sweep.gain_min_label == "—"
    assert sweep.zero_label_opacity == "0"


def test_a_solved_sweep_has_two_series_of_equal_length(sweep: SweepState) -> None:
    _solve(sweep)

    assert len(sweep.reference_points.split()) == 36
    assert len(sweep.advisor_points.split()) == 36


def test_the_axis_always_includes_the_baseline(sweep: SweepState) -> None:
    """The series measure gain *over* aligned, so zero has to be on the chart even
    when every advisor beat it."""
    _solve(sweep)

    assert float(sweep.gain_min_label.rstrip("%")) <= 0.0
    assert float(sweep.gain_max_label.rstrip("%")) >= 0.0
    assert sweep.zero_label_opacity == "1"


def test_the_ticks_are_round_numbers(sweep: SweepState) -> None:
    """Seven ticks would label the direction axis 58, 117, 175 -- accurate and
    unreadable. Eight divides both ranges cleanly."""
    _solve(sweep)
    assert [tick["label"] for tick in sweep.x_ticks] == [
        "0°", "50°", "100°", "150°", "200°", "250°", "300°", "350°"
    ]

    sweep.choose_axis("speed")
    _solve(sweep)
    assert [tick["label"] for tick in sweep.x_ticks] == [
        "4.0", "5.5", "7.0", "8.5", "10.0", "11.5", "13.0", "14.5"
    ]


def test_the_table_marks_a_good_capture(sweep: SweepState) -> None:
    _solve(sweep)
    westerly = next(row for row in sweep.rows if row["condition"] == "270.0°")

    assert westerly["baseline"] == "2.109"
    assert westerly["reference"] == "2.180"
    assert westerly["reference_gain"] == "+3.37%"
    assert westerly["advisor_gain"] == "+3.01%"
    assert westerly["captured"] == "89.4%"
    assert westerly["captured_colour"] == "var(--stat-good)"


def test_the_table_shows_a_dash_where_nothing_was_available(sweep: SweepState) -> None:
    _solve(sweep)
    crosswind = next(row for row in sweep.rows if row["condition"] == "0.0°")

    assert crosswind["captured"] == "—"
    assert crosswind["captured_colour"] == "var(--ink-2)"


def test_the_progress_note_counts_conditions(sweep: SweepState) -> None:
    assert sweep.progress_note == "0 of 36 conditions solved"

    _solve(sweep)

    assert sweep.progress_note == "36 of 36 conditions solved"
    assert sweep.progress_percent == "100.0%"


def test_a_sweep_with_no_adjustable_set_uses_the_whole_farm(
    workbench: WorkbenchState, sweep: SweepState
) -> None:
    """A sweep of nothing would be a chart of zeroes; "what could this layout do"
    is the more useful default."""
    workbench.adjustable_ids = []

    _solve(sweep)

    assert sweep.has_points
    assert any(row["captured"] != "—" for row in sweep.rows)
