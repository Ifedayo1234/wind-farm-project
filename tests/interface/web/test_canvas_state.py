"""What the canvas is given, and what it hands back.

The canvas paints itself, so there is nothing here about pixels. What is testable
is the contract either side of it: that the readouts it displays are computed on
the server, that placing and moving arrive as distinct intentions, and that the
presets produce layouts steering can actually do something with.
"""

from __future__ import annotations

import itertools

import pytest

from agentic_wind_farm.interface.web.engine import MAX_TURBINES, ROTOR_DIAMETER
from agentic_wind_farm.interface.web.state import CanvasState, WorkbenchState

# --------------------------------------------------------------------------
# What goes to the browser
# --------------------------------------------------------------------------


def test_the_canvas_is_handed_figures_it_cannot_compute_itself(
    canvas: CanvasState,
) -> None:
    """The browser has its own copy of the wake model, for shading only.

    Power and loss are formatted here and passed in, so a drift between the two
    implementations can never change a number the user reads.
    """
    marks = canvas.canvas_turbines

    assert [mark["name"] for mark in marks] == ["T0", "T1"]
    assert marks[0]["readout"] == "1.754 MW · 0.0%"
    assert marks[1]["readout"] == "0.355 MW · 79.8%"


def test_each_mark_carries_the_geometry_the_canvas_needs(canvas: CanvasState) -> None:
    """Position in metres and yaw in degrees -- the canvas converts to pixels."""
    mark = canvas.canvas_turbines[1]

    assert mark == {
        "id": 1,
        "x": 500.0,
        "y": 0.0,
        "yaw": 0.0,
        "name": "T1",
        "readout": "0.355 MW · 79.8%",
    }


def test_labels_can_be_turned_off_because_they_collide(canvas: CanvasState) -> None:
    """At sixteen turbines permanent labels overlap, so the design made them
    optional rather than dropping them."""
    assert canvas.show_labels

    canvas.toggle_labels()

    assert not canvas.show_labels


# --------------------------------------------------------------------------
# Placing and moving
# --------------------------------------------------------------------------


def test_a_click_in_empty_space_places_a_turbine_there(
    workbench: WorkbenchState,
) -> None:
    """The browser sends world metres; the id is assigned on the server."""
    workbench.place_turbine({"x": 1000.0, "y": 250.0})

    assert workbench.turbine_count == 3
    assert workbench.selected is not None
    assert (workbench.selected.x, workbench.selected.y) == (1000.0, 250.0)


def test_a_finished_drag_moves_exactly_one_machine(workbench: WorkbenchState) -> None:
    """A drag reports ``{id, x, y}``, not a new world, so nothing is diffed."""
    before = [(t.id, t.x, t.y) for t in workbench.turbines]

    workbench.move_turbine({"id": 1, "x": 900.0, "y": -120.0})

    moved = next(t for t in workbench.turbines if t.id == 1)
    unmoved = next(t for t in workbench.turbines if t.id == 0)
    assert (moved.x, moved.y) == (900.0, -120.0)
    assert (unmoved.x, unmoved.y) == (before[0][1], before[0][2])


def test_moving_a_machine_preserves_its_yaw(workbench: WorkbenchState) -> None:
    """Dragging changes where a turbine is, not how it is pointing."""
    workbench.select(0)
    workbench.set_selected_yaw(17.5)

    workbench.move_turbine({"id": 0, "x": 50.0, "y": 50.0})

    assert workbench.turbines[0].yaw == pytest.approx(17.5)


def test_moving_a_machine_that_no_longer_exists_is_harmless(
    workbench: WorkbenchState,
) -> None:
    """A drag can outlive its turbine if a preset loads mid-gesture."""
    workbench.move_turbine({"id": 999, "x": 0.0, "y": 0.0})

    assert workbench.turbine_count == 2


def test_the_canvas_is_told_when_the_farm_is_full(workbench: WorkbenchState, canvas: CanvasState) -> None:
    """So it can refuse the click locally rather than sending one that is ignored."""
    assert not canvas.at_capacity

    workbench.load_preset("grid4")

    assert canvas.at_capacity
    assert canvas.turbine_count == MAX_TURBINES
    assert "ceiling" in canvas.capacity_note


def test_the_add_button_places_the_next_machine_somewhere_useful(
    workbench: WorkbenchState,
) -> None:
    """Four diameters downstream of the last, not on top of it."""
    last = workbench.turbines[-1]

    workbench.append_turbine()

    added = workbench.turbines[-1]
    assert added.x == pytest.approx(last.x + 4 * ROTOR_DIAMETER)
    assert added.y == pytest.approx(last.y)


def test_the_add_button_works_on_an_empty_farm(workbench: WorkbenchState) -> None:
    workbench.turbines = []

    workbench.append_turbine()

    assert workbench.turbine_count == 1


# --------------------------------------------------------------------------
# Presets
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "expected_count"),
    [("row", 4), ("grid3", 9), ("grid4", 16), ("reference", 2)],
)
def test_each_preset_loads_the_layout_it_promises(
    workbench: WorkbenchState, name: str, expected_count: int
) -> None:
    workbench.load_preset(name)

    assert workbench.turbine_count == expected_count
    assert workbench.adjustable_ids
    assert workbench.selected is not None


@pytest.mark.parametrize("name", ["row", "grid3", "grid4", "reference"])
def test_no_preset_stacks_two_rotors_on_top_of_each_other(
    workbench: WorkbenchState, name: str
) -> None:
    """Closer than one diameter is a collision, not a layout, and the canvas
    would flag it. A shipped preset should never trip that warning."""
    workbench.load_preset(name)

    for a, b in itertools.combinations(workbench.turbines, 2):
        separation = ((a.x - b.x) ** 2 + (a.y - b.y) ** 2) ** 0.5
        assert separation >= ROTOR_DIAMETER, f"{name}: {separation / ROTOR_DIAMETER:.2f} D apart"


@pytest.mark.parametrize("name", ["row", "grid3", "grid4"])
def test_every_multi_turbine_preset_has_a_wake_to_steer(
    workbench: WorkbenchState, name: str
) -> None:
    """A preset where nothing is waked would be a dead end: there would be no
    gain available and no reason for the instrument to be open."""
    workbench.load_preset(name)

    assert workbench._snapshot.most_waked


def test_the_grids_are_staggered_so_steering_has_something_to_do(
    workbench: WorkbenchState,
) -> None:
    """A perfectly aligned grid is close to the worst case for wake steering:
    every machine hides directly behind another and deflection has nowhere to go.
    The design offsets alternate rows."""
    workbench.load_preset("grid3")

    rows = {}
    for turbine in workbench.turbines:
        rows.setdefault(round(turbine.y), []).append(turbine.x)
    first, second = (rows[key] for key in sorted(rows)[:2])

    assert min(first) != min(second)


def test_the_reference_preset_restores_the_whole_operating_point(
    workbench: WorkbenchState,
) -> None:
    """It is a validation case, not just a layout: the wind matters as much as
    the positions, so loading it has to reset the conditions too."""
    workbench.set_wind_speed(14.0)
    workbench.set_wind_direction(45.0)
    workbench.set_turbulence(0.2)

    workbench.load_preset("reference")

    assert workbench.wind_speed == pytest.approx(8.0)
    assert workbench.wind_direction == pytest.approx(270.0)
    assert workbench.turbulence == pytest.approx(0.06)
    assert workbench._snapshot.farm_mw == pytest.approx(2.109, abs=0.001)


def test_an_unknown_preset_name_falls_back_to_the_reference_case(
    workbench: WorkbenchState,
) -> None:
    workbench.load_preset("nonsense")

    assert workbench.turbine_count == 2
