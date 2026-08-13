"""Workbench state: the inputs, one shared evaluation, and the panels' views of it.

Three things shape this module.

**No domain models are stored.** Reflex serialises every non-backend var to the
client, and the domain's frozen models carry tuples and property-derived values
that are the wrong shape for that. They are built inside :attr:`WorkbenchState._snapshot`
and the results flattened to primitives.

**Turbines carry a stable id.** The domain addresses turbines by index, which
cannot survive a deletion: delete T0 and every selection, adjustable flag and
sort position silently shifts. An id can.

**Panels are substates.** Reflex compiles one React context per state class, so a
delta only re-renders the panels whose vars actually changed. Moving a slider
touches the canvas, curve, summary and table, and leaves the advisor, search,
history and sweep panels alone.
"""

from __future__ import annotations

import asyncio
import random
import time
from dataclasses import dataclass, replace

import reflex as rx

from agentic_wind_farm.application.observation import build_observation
from agentic_wind_farm.application.serial_refine import SerialRefineOptimiser
from agentic_wind_farm.application.sweep_optimiser import SearchTooLargeError
from agentic_wind_farm.domain.constraints import YawConstraints
from agentic_wind_farm.domain.models import (
    AtmosphericConditions,
    FarmLayout,
    YawSettings,
)
from agentic_wind_farm.infrastructure.analytic_simulator import CUT_IN_MS, CUT_OUT_MS
from agentic_wind_farm.infrastructure.groq_advisor import GroqAdvisorError
from agentic_wind_farm.infrastructure.stub_advisor import (
    STUB_MODEL_NAME,
    ForcedOutcome,
    StubYawAdvisor,
)
from agentic_wind_farm.interface.web import formats as fmt
from agentic_wind_farm.interface.web import geometry
from agentic_wind_farm.interface.web import tokens as tk
from agentic_wind_farm.interface.web.engine import (
    DEFAULT_CONSTRAINTS,
    HAS_GROQ_CREDENTIALS,
    MAX_TURBINES,
    ROTOR_DIAMETER,
    SEARCH_CANDIDATE_CEILING,
    analytic,
    best_candidate,
)
from agentic_wind_farm.interface.web.search import candidate_total, run_exhaustive
from agentic_wind_farm.interface.web.sweep import (
    DIRECTION_RANGE,
    SPEED_RANGE,
    SweepAxis,
    SweepPoint,
    axis_values,
    run_sweep,
)
from agentic_wind_farm.interface.web.sweep import finding as sweep_finding

# The domain requires a strictly positive turbulence intensity, but the design's
# slider starts at zero. Clamp rather than reject: a zero-turbulence atmosphere
# is not physical anyway, and refusing to render is a worse answer than nudging
# the value by a thousandth.
_MIN_TURBULENCE = 1e-3

_WAKED_BARS = 4
"""How many turbines the "most waked" list shows, per the design."""


@dataclass(frozen=True, slots=True)
class Turbine:
    """A turbine as the interface holds it: a position, an angle and an identity."""

    id: int
    x: float
    y: float
    yaw: float


@dataclass(frozen=True, slots=True)
class TurbineRow:
    """One turbine's results, flattened and pre-formatted for rendering."""

    id: int
    index: int
    name: str
    x_d: float
    y_d: float
    yaw: float
    power_mw: float
    clean_mw: float
    loss_fraction: float
    delta_mw: float


@dataclass(frozen=True, slots=True)
class Snapshot:
    """Everything derived from one farm state, computed once per change.

    Deliberately primitives only. Every panel reads this, so it is the single
    place the simulator is called from during a render.
    """

    farm_mw: float
    baseline_mw: float
    gain_mw: float
    gain_percent: float
    farm_loss_fraction: float
    clean_total_mw: float
    rows: tuple[TurbineRow, ...]
    most_waked: tuple[int, ...]

    @property
    def is_empty(self) -> bool:
        return not self.rows


_EMPTY_SNAPSHOT = Snapshot(
    farm_mw=0.0,
    baseline_mw=0.0,
    gain_mw=0.0,
    gain_percent=0.0,
    farm_loss_fraction=0.0,
    clean_total_mw=0.0,
    rows=(),
    most_waked=(),
)


# The design's yaw-step choices. Discrete rather than a continuous slider because
# the candidate count is exponential in the step: the interesting question is not
# "what step" but "which of these is affordable".
YAW_STEPS: tuple[float, ...] = (0.5, 1.0, 2.0, 2.5, 5.0, 7.5, 10.0, 15.0)
_DEFAULT_STEP_INDEX = 4  # five degrees

_SLOW_BUT_FEASIBLE = 50_000

_REFERENCE_BLURBS = {
    "exhaustive": (
        "Exact, and it dies past three adjustable turbines. "
        "Every candidate is evaluated."
    ),
    "serial": (
        "Near-optimal and it scales to sixteen. "
        "One turbine refined at a time, two passes."
    ),
}



def reference_layout() -> list[Turbine]:
    """The two-turbine validation case: 500 m apart, four rotor diameters.

    The same layout the FLORIS integration test pins, so the figures on screen
    at startup are ones that can be checked against the reference solver.
    """
    return [Turbine(id=0, x=0.0, y=0.0, yaw=0.0), Turbine(id=1, x=500.0, y=0.0, yaw=0.0)]


class WorkbenchState(rx.State):
    """The inputs, and the one evaluation every panel is a view of."""

    # Factories rather than literals. Reflex does deep-copy list defaults per
    # state tree -- verified -- but a factory says so at the definition instead
    # of relying on the reader knowing that.
    turbines: list[Turbine] = rx.field(default_factory=reference_layout)
    wind_speed: float = 8.0
    wind_direction: float = 270.0
    turbulence: float = 0.06
    selected_id: int = 0
    adjustable_ids: list[int] = rx.field(default_factory=lambda: [0])
    next_turbine_id: int = 2

    # The yaw step, the reference method, and the reference optimum itself all live
    # here rather than in the search panel, because more than one panel depends on
    # them: the advisor's scorecard has to know which reference it was measured
    # against and what that reference achieved. Sibling substates cannot read each
    # other, and this is shared data rather than one card's private business.
    step_index: int = 4  # five degrees
    method: str = "exhaustive"
    reference_yaw: list[float] = rx.field(default_factory=list)
    reference_gain_percent: float = 0.0
    reference_method: str = ""

    # The advisor's outcome sits here for the same reason: the run history records
    # which advisor produced a run and how much of the available gain it captured,
    # and it cannot reach into a sibling panel to find out.
    advisor_stage: str = "idle"
    advisor_yaw: list[float] = rx.field(default_factory=list)
    advisor_gain_percent: float = 0.0

    control_epoch: int = 0
    """Bumped whenever something *other than* a slider changes a slider's value.

    The range inputs are deliberately uncontrolled: binding ``value`` to state
    puts a round trip between the cursor and the thumb, and the thumb visibly
    snaps backwards while dragging. Uncontrolled inputs do not follow state
    though, so when a preset, a reset, or the compass dial changes a value the
    input has to be remounted to pick it up. This counter is part of the input's
    React key, which is what forces that.
    """

    # ---------------------------------------------------------------- derived

    @rx.var(cache=True)
    def _snapshot(self) -> Snapshot:
        """The current farm state and its aligned baseline, in one pass.

        A backend var -- the leading underscore is what makes it one -- so this
        never crosses the wire. Panels expose small formatted vars derived from
        it instead.
        """
        if not self.turbines:
            return _EMPTY_SNAPSHOT

        layout = self._layout()
        conditions = self._conditions()
        current = analytic.evaluate_detailed(layout, conditions, self._yaw())
        baseline = analytic.evaluate_detailed(layout, conditions, YawSettings.zeros(len(self.turbines)))

        farm_w = current.farm_power_w
        baseline_w = baseline.farm_power_w
        freestream_w = current.freestream_power_w

        rows = tuple(
            TurbineRow(
                id=turbine.id,
                index=index,
                name=f"T{index}",
                x_d=turbine.x / ROTOR_DIAMETER,
                y_d=turbine.y / ROTOR_DIAMETER,
                yaw=turbine.yaw,
                power_mw=detailed.power_w / 1e6,
                clean_mw=detailed.freestream_power_w / 1e6,
                loss_fraction=detailed.wake_loss_fraction,
                delta_mw=(detailed.power_w - aligned.power_w) / 1e6,
            )
            for index, (turbine, detailed, aligned) in enumerate(
                zip(self.turbines, current.turbines, baseline.turbines, strict=True)
            )
        )

        return Snapshot(
            farm_mw=farm_w / 1e6,
            baseline_mw=baseline_w / 1e6,
            gain_mw=(farm_w - baseline_w) / 1e6,
            gain_percent=(
                (farm_w - baseline_w) / baseline_w * 100.0 if baseline_w > 0.0 else 0.0
            ),
            farm_loss_fraction=(
                1.0 - farm_w / freestream_w if freestream_w > 0.0 else 0.0
            ),
            clean_total_mw=freestream_w / 1e6,
            rows=rows,
            # Reuse the observation builder rather than applying a second
            # threshold here, so the panel agrees with whatever the advisor is
            # told about which machines are meaningfully waked.
            most_waked=build_observation(
                layout, current.to_farm_evaluation(), DEFAULT_CONSTRAINTS
            ).most_waked_turbines,
        )

    @rx.var(cache=True)
    def has_turbines(self) -> bool:
        return bool(self.turbines)

    @rx.var(cache=True)
    def turbine_count(self) -> int:
        return len(self.turbines)

    @rx.var(cache=True)
    def selected(self) -> Turbine | None:
        return next((t for t in self.turbines if t.id == self.selected_id), None)

    @rx.var(cache=True)
    def conditions_summary(self) -> str:
        """The header readout: what the farm is being asked to do."""
        return (
            f"{fmt.f1(self.wind_speed)} m/s · {fmt.f1(self.wind_direction)}° · "
            f"TI {fmt.fixed(self.turbulence, 3)} · {len(self.turbines)} turbines"
        )

    # ------------------------------------------------------------- domain glue

    def _layout(self) -> FarmLayout:
        return FarmLayout(
            x=tuple(t.x for t in self.turbines), y=tuple(t.y for t in self.turbines)
        )

    def _conditions(self) -> AtmosphericConditions:
        return AtmosphericConditions(
            wind_speed=self.wind_speed,
            wind_direction=self.wind_direction % 360.0,
            turbulence_intensity=max(_MIN_TURBULENCE, self.turbulence),
        )

    def _yaw(self) -> YawSettings:
        return YawSettings(angles=tuple(t.yaw for t in self.turbines))

    @rx.var(cache=True)
    def yaw_step(self) -> float:
        return YAW_STEPS[min(max(self.step_index, 0), len(YAW_STEPS) - 1)]

    def _constraints(self) -> YawConstraints:
        """The admissible grid at the chosen step, used by every searcher."""
        return YawConstraints(min_deg=-30.0, max_deg=30.0, step_deg=self.yaw_step)

    # ---------------------------------------------------------------- handlers
    # There is no State.set_* in this Reflex version: state_auto_setters
    # defaults to False, so every control needs an explicit handler.

    @rx.event
    def select(self, turbine_id: int) -> None:
        self.selected_id = turbine_id

    @rx.event
    def set_wind_speed(self, value: float) -> None:
        self.wind_speed = min(max(float(value), 0.1), 28.0)

    @rx.event
    def set_wind_direction(self, value: float) -> None:
        self.wind_direction = float(value) % 360.0

    @rx.event
    def commit_wind_direction(self, value: float) -> None:
        """The dial, on release. Bumps the epoch so the slider follows it."""
        self.wind_direction = float(value) % 360.0
        self.control_epoch += 1

    @rx.event
    def nudge_wind_direction(self, delta: float) -> None:
        self.wind_direction = (self.wind_direction + delta) % 360.0
        self.control_epoch += 1

    @rx.event
    def set_turbulence(self, value: float) -> None:
        self.turbulence = min(max(float(value), 0.0), 0.4)

    @rx.event
    def set_selected_yaw(self, value: float) -> None:
        self._replace_selected(yaw=DEFAULT_CONSTRAINTS.clamp(float(value)))

    @rx.event
    def reset_selected_yaw(self) -> None:
        self._replace_selected(yaw=0.0)
        self.control_epoch += 1

    @rx.event
    def nudge_selected_yaw(self, key: str, modifiers: dict[str, bool]) -> None:
        """Arrow keys nudge the selected rotor: 0.5 degrees, or 5 with shift.

        Registered on the window rather than an element, so it works without the
        user first having to find something to focus. The yaw slider stops the
        event propagating, so a focused slider is not nudged twice.
        """
        if key not in {"ArrowLeft", "ArrowRight"}:
            return
        selected = self.selected
        if selected is None:
            return
        step = 5.0 if modifiers.get("shift_key") else 0.5
        delta = step if key == "ArrowRight" else -step
        self._replace_selected(yaw=DEFAULT_CONSTRAINTS.clamp(selected.yaw + delta))
        self.control_epoch += 1

    @rx.event
    def delete_selected(self) -> None:
        remaining = [t for t in self.turbines if t.id != self.selected_id]
        if len(remaining) == len(self.turbines):
            return
        self.turbines = remaining
        self.adjustable_ids = [i for i in self.adjustable_ids if i != self.selected_id]
        self.selected_id = remaining[0].id if remaining else -1

    @rx.event
    def add_turbine(self, x: float, y: float) -> None:
        """Place a turbine, unless the farm is already at the design ceiling."""
        if len(self.turbines) >= MAX_TURBINES:
            return
        turbine = Turbine(id=self.next_turbine_id, x=float(x), y=float(y), yaw=0.0)
        self.next_turbine_id += 1
        self.turbines = [*self.turbines, turbine]
        self.selected_id = turbine.id

    @rx.event
    def place_turbine(self, point: dict[str, float]) -> None:
        """The canvas was clicked in empty space.

        The browser knows where, but not what id to use, so it sends world metres
        and the id is assigned here.
        """
        self.add_turbine(float(point["x"]), float(point["y"]))

    @rx.event
    def move_turbine(self, moved: dict[str, float]) -> None:
        """A drag finished. Fired once, on release, never per frame."""
        turbine_id = int(moved["id"])
        x = float(moved["x"])
        y = float(moved["y"])
        self.turbines = [
            replace(t, x=x, y=y) if t.id == turbine_id else t for t in self.turbines
        ]

    @rx.event
    def append_turbine(self) -> None:
        """The "Add turbine" button: four diameters downstream of the last one.

        Somewhere useful rather than at the origin, since a turbine on top of
        another one is the least helpful default available.
        """
        last = self.turbines[-1] if self.turbines else Turbine(id=-1, x=-2 * ROTOR_DIAMETER, y=0.0, yaw=0.0)
        self.add_turbine(last.x + 4 * ROTOR_DIAMETER, last.y)

    @rx.event
    def load_preset(self, name: str) -> None:
        """The design's four starting points.

        Spacings are in rotor diameters because that is what wake behaviour
        scales with. The grids are staggered so that not every machine sits
        directly behind another -- a perfectly aligned grid is the one layout
        where steering has almost nothing to work with.
        """
        d = ROTOR_DIAMETER
        if name == "row":
            positions = [(i * 4 * d, 0.0) for i in range(4)]
            adjustable = [0, 1, 2]
        elif name == "grid3":
            positions = [
                (col * 5 * d + (row % 2) * 1.5 * d, row * 3 * d)
                for row in range(3)
                for col in range(3)
            ]
            adjustable = [0, 1, 3, 4]
        elif name == "grid4":
            positions = [
                (col * 5 * d + (row % 2) * 2.5 * d, row * 3 * d)
                for row in range(4)
                for col in range(4)
            ]
            adjustable = [0, 1, 2]
        else:
            positions = [(0.0, 0.0), (500.0, 0.0)]
            adjustable = [0]
            # The reference case is a whole operating point, not just a layout.
            self.wind_speed = 8.0
            self.wind_direction = 270.0
            self.turbulence = 0.06

        self.load_layout(positions, adjustable)

    @rx.event
    def load_layout(self, positions: list[tuple[float, float]], adjustable: list[int]) -> None:
        """Replace the farm wholesale, as the presets do.

        ``adjustable`` is given as positions in the new list, since the ids do
        not exist yet.
        """
        turbines = [
            Turbine(id=self.next_turbine_id + offset, x=x, y=y, yaw=0.0)
            for offset, (x, y) in enumerate(positions)
        ]
        self.next_turbine_id += len(turbines)
        self.turbines = turbines
        self.selected_id = turbines[0].id if turbines else -1
        self.adjustable_ids = [
            turbines[i].id for i in adjustable if 0 <= i < len(turbines)
        ]
        self.control_epoch += 1

    def _replace_selected(self, **changes: float) -> None:
        self.turbines = [
            replace(t, **changes) if t.id == self.selected_id else t
            for t in self.turbines
        ]


class SummaryState(WorkbenchState):
    """The farm summary card: one big number and what it is worth."""

    @rx.var(cache=True)
    def farm_power(self) -> str:
        return fmt.f3(self._snapshot.farm_mw)

    @rx.var(cache=True)
    def gain_percent_text(self) -> str:
        return fmt.signed_percent(self._snapshot.gain_percent)

    @rx.var(cache=True)
    def gain_word(self) -> str:
        gain = self._snapshot.gain_percent
        if abs(gain) < 0.005:
            return "unchanged"
        return "improved" if gain > 0 else "worse"

    @rx.var(cache=True)
    def gain_colour(self) -> str:
        gain = self._snapshot.gain_percent
        if abs(gain) < 0.005:
            return tk.INK_3
        return tk.STAT_GOOD if gain > 0 else tk.STAT_CRIT

    @rx.var(cache=True)
    def gain_detail(self) -> str:
        snapshot = self._snapshot
        return (
            f"{fmt.sgn3(snapshot.gain_mw)} MW against the aligned baseline of "
            f"{fmt.f3(snapshot.baseline_mw)} MW"
        )

    @rx.var(cache=True)
    def farm_loss(self) -> str:
        return fmt.percent(self._snapshot.farm_loss_fraction)

    @rx.var(cache=True)
    def clean_total(self) -> str:
        return fmt.megawatts(self._snapshot.clean_total_mw)

    @rx.var(cache=True)
    def waked_bars(self) -> list[dict[str, str]]:
        """The top few waked turbines, deepest first, as ready-to-render bars."""
        snapshot = self._snapshot
        ranked = sorted(snapshot.rows, key=lambda row: row.loss_fraction, reverse=True)
        return [
            {
                "id": str(row.id),
                "name": row.name,
                "loss": fmt.percent(row.loss_fraction),
                "width": f"{min(100.0, row.loss_fraction * 100.0):.1f}%",
                "colour": (
                    tk.SEQ_700
                    if row.loss_fraction > 0.5
                    else tk.SEQ_550
                    if row.loss_fraction > 0.2
                    else tk.SEQ_400
                ),
            }
            for row in ranked[:_WAKED_BARS]
        ]

    @rx.var(cache=True)
    def nothing_is_waked(self) -> bool:
        """True when no machine sits downstream of another at this direction.

        The design shows an explanation rather than a list of zeroes, because the
        right action here is to leave the rotors alone: steering can only lose
        power when there is no wake to move.
        """
        return bool(self.turbines) and not self._snapshot.most_waked


class TableState(WorkbenchState):
    """The per-turbine results table, and its sort order."""

    sort_key: str = "index"
    sort_descending: bool = False

    @rx.event
    def sort_by(self, key: str) -> None:
        """Toggle direction on the active column, else adopt the new column.

        Power and wake loss start descending, because the interesting end of
        those columns is the top.
        """
        if key == self.sort_key:
            self.sort_descending = not self.sort_descending
        else:
            self.sort_key = key
            self.sort_descending = key in {"power", "loss"}

    @rx.var(cache=True)
    def rows(self) -> list[dict[str, str]]:
        keys = {
            "index": lambda row: row.index,
            "x": lambda row: row.x_d,
            "y": lambda row: row.y_d,
            "yaw": lambda row: row.yaw,
            "power": lambda row: row.power_mw,
            "loss": lambda row: row.loss_fraction,
        }
        ordered = sorted(
            self._snapshot.rows,
            key=keys.get(self.sort_key, keys["index"]),
            reverse=self.sort_descending,
        )
        return [
            {
                "id": str(row.id),
                "name": row.name,
                "x": fmt.f2(row.x_d),
                "y": fmt.f2(row.y_d),
                "yaw": fmt.degrees(row.yaw),
                "power": fmt.f3(row.power_mw),
                "clean": fmt.f3(row.clean_mw),
                "loss": fmt.percent(row.loss_fraction),
                "delta": fmt.sgn3(row.delta_mw),
                "row_background": (
                    tk.STEER_WASH if row.id == self.selected_id else "transparent"
                ),
                "name_colour": tk.STEER if row.id == self.selected_id else tk.INK,
                "yaw_colour": self._yaw_colour(row.yaw),
                "delta_colour": self._delta_colour(row.delta_mw),
            }
            for row in ordered
        ]

    @staticmethod
    def _yaw_colour(yaw: float) -> str:
        if DEFAULT_CONSTRAINTS.is_at_bound(yaw, tolerance=1e-6):
            return tk.STAT_WARN
        return tk.INK_3 if yaw == 0.0 else tk.STEER

    @staticmethod
    def _delta_colour(delta_mw: float) -> str:
        if abs(delta_mw) < 0.0005:
            return tk.INK_3
        return tk.STAT_GOOD if delta_mw > 0 else tk.STAT_CRIT


class ConditionsState(WorkbenchState):
    """Labels and warnings for the wind inputs.

    Every one of these is prose about a number rather than the number itself.
    The design's view is that a bare "8.0" tells a reader less than "8.0 m/s,
    between cut-in and rated", and that a turbulence intensity is misread as a
    percentage often enough to be worth a caption.
    """

    @rx.var(cache=True)
    def wind_speed_label(self) -> str:
        return f"{fmt.f1(self.wind_speed)} m/s"

    @rx.var(cache=True)
    def operating_note(self) -> str:
        """Where this wind speed sits in the turbine's operating window."""
        if self.wind_speed < CUT_IN_MS:
            return f"below cut-in ({fmt.f1(CUT_IN_MS)} m/s) — no turbine produces power"
        if self.wind_speed > CUT_OUT_MS:
            return f"above cut-out ({fmt.f1(CUT_OUT_MS)} m/s) — machines are shut down"
        return "cut-in 3 · rated 11.4 · cut-out 25 m/s"

    @rx.var(cache=True)
    def operating_colour(self) -> str:
        outside = self.wind_speed < CUT_IN_MS or self.wind_speed > CUT_OUT_MS
        return tk.STAT_CRIT if outside else tk.INK_3

    @rx.var(cache=True)
    def wind_direction_label(self) -> str:
        return f"{fmt.f1(self.wind_direction)}{fmt.DEGREE_SIGN}"

    @rx.var(cache=True)
    def wind_direction_prose(self) -> str:
        """Both halves of the convention, because it is the classic trap.

        A wind direction names where the wind comes *from*. Saying where it is
        going as well removes any doubt about which way the wakes point.
        """
        from_point = fmt.cardinal(self.wind_direction)
        to_point = fmt.cardinal(self.wind_direction + 180.0)
        return f"Wind from the {from_point}, blowing {to_point}."

    @rx.var(cache=True)
    def turbulence_label(self) -> str:
        return f"{fmt.fixed(self.turbulence, 3)} ({fmt.percent(self.turbulence)})"


class SelectionState(WorkbenchState):
    """The selected turbine's own readout.

    Deliberately shows the same three figures as its row in the table. The table
    is for comparing machines; this is for working on one, and having to find the
    row again after every nudge would be worse than repeating three numbers.
    """

    @rx.var(cache=True)
    def has_selection(self) -> bool:
        return self.selected is not None

    @rx.var(cache=True)
    def selected_row(self) -> TurbineRow | None:
        selected_id = self.selected_id
        return next((r for r in self._snapshot.rows if r.id == selected_id), None)

    @rx.var(cache=True)
    def selected_name(self) -> str:
        row = self.selected_row
        return row.name if row else ""

    @rx.var(cache=True)
    def selected_position(self) -> str:
        row = self.selected_row
        return f"{fmt.f2(row.x_d)}, {fmt.f2(row.y_d)} D" if row else ""

    @rx.var(cache=True)
    def selected_yaw(self) -> float:
        selected = self.selected
        return selected.yaw if selected else 0.0

    @rx.var(cache=True)
    def selected_yaw_label(self) -> str:
        selected = self.selected
        return fmt.degrees(selected.yaw) if selected else ""

    @rx.var(cache=True)
    def selected_at_bound(self) -> bool:
        selected = self.selected
        return selected is not None and DEFAULT_CONSTRAINTS.is_at_bound(
            selected.yaw, tolerance=1e-6
        )

    @rx.var(cache=True)
    def selected_yaw_colour(self) -> str:
        return tk.STAT_WARN if self.selected_at_bound else tk.INK

    @rx.var(cache=True)
    def selected_bound_note(self) -> str:
        """Empty rather than absent, so the card does not change height."""
        if not self.selected_at_bound:
            return ""
        return (
            f"at the ±{fmt.fixed(DEFAULT_CONSTRAINTS.max_deg, 0)}"
            f"{fmt.DEGREE_SIGN} load limit"
        )

    @rx.var(cache=True)
    def selected_power(self) -> str:
        row = self.selected_row
        return fmt.megawatts(row.power_mw) if row else ""

    @rx.var(cache=True)
    def selected_clean(self) -> str:
        row = self.selected_row
        return fmt.megawatts(row.clean_mw) if row else ""

    @rx.var(cache=True)
    def selected_loss(self) -> str:
        row = self.selected_row
        return fmt.percent(row.loss_fraction) if row else ""


class CanvasState(WorkbenchState):
    """What the layout canvas needs, and nothing more.

    The canvas is a wrapped JSX component, so it does its own painting and
    pointer handling. What it cannot do is compute a figure anyone would quote:
    the per-turbine readouts are formatted here and passed in, so the browser
    only ever shades a picture.
    """

    show_labels: bool = True

    @rx.event
    def toggle_labels(self) -> None:
        self.show_labels = not self.show_labels

    @rx.var(cache=True)
    def at_capacity(self) -> bool:
        return len(self.turbines) >= MAX_TURBINES

    @rx.var(cache=True)
    def canvas_turbines(self) -> list[dict[str, object]]:
        """Positions, angles, and a pre-formatted power and loss readout."""
        rows = {row.id: row for row in self._snapshot.rows}
        return [
            {
                "id": turbine.id,
                "x": turbine.x,
                "y": turbine.y,
                "yaw": turbine.yaw,
                "name": rows[turbine.id].name if turbine.id in rows else "",
                "readout": (
                    f"{fmt.f3(rows[turbine.id].power_mw)} MW · "
                    f"{fmt.percent(rows[turbine.id].loss_fraction)}"
                    if turbine.id in rows
                    else ""
                ),
            }
            for turbine in self.turbines
        ]

    @rx.var(cache=True)
    def capacity_note(self) -> str:
        if self.at_capacity:
            return f"{MAX_TURBINES} turbines — the design's ceiling"
        return f"grid 1 D = {fmt.fixed(ROTOR_DIAMETER, 0)} m"


@dataclass(frozen=True, slots=True)
class CurveMarker:
    """A point on the power-vs-yaw curve, in viewBox coordinates."""

    x: float
    y: float
    angle: float
    power_mw: float


class CurveState(WorkbenchState):
    """Farm power as the selected turbine sweeps its whole yaw range.

    This is the panel that makes the trade-off legible. The farm summary says
    what the current setting is worth; this says what every *other* setting would
    have been worth, which is the difference between a number and an argument.

    The whole sweep is one batched simulator call -- the port is batch-first for
    exactly this -- so it costs about a millisecond even at sixteen turbines.
    """

    @rx.var(cache=True)
    def _curve(self) -> dict[str, object]:
        """The 61-point sweep, pre-mapped onto the chart's coordinates.

        A backend var: the raw series is never sent, only the strings the SVG
        needs.
        """
        selected = self.selected
        if selected is None or not self.turbines:
            return {}

        index = next(i for i, t in enumerate(self.turbines) if t.id == selected.id)
        angles = DEFAULT_CONSTRAINTS.candidates()
        held = [t.yaw for t in self.turbines]
        batch = [
            YawSettings(
                angles=tuple(
                    angle if i == index else held[i] for i in range(len(held))
                )
            )
            for angle in angles
        ]
        powers = [
            evaluation.farm_power_mw
            for evaluation in analytic.evaluate(self._layout(), self._conditions(), batch)
        ]

        low, high = geometry.pad_range(min(powers), max(powers))
        x_axis, y_axis = geometry.curve_axes(angles[0], angles[-1], low, high)

        # Ties are real here, so the choice is made by an explicit policy rather
        # than by list order. See engine.best_candidate.
        best_at = best_candidate([p * 1e6 for p in powers], [(a,) for a in angles])
        snapshot = self._snapshot
        return {
            "points": geometry.polyline_points(
                (x_axis.to_view(a), y_axis.to_view(p))
                for a, p in zip(angles, powers, strict=True)
            ),
            "baseline_y": y_axis.to_view(snapshot.baseline_mw),
            "optimum": CurveMarker(
                x=x_axis.to_view(angles[best_at]),
                y=y_axis.to_view(powers[best_at]),
                angle=angles[best_at],
                power_mw=powers[best_at],
            ),
            "current": CurveMarker(
                x=x_axis.to_view(selected.yaw),
                y=y_axis.to_view(snapshot.farm_mw),
                angle=selected.yaw,
                power_mw=snapshot.farm_mw,
            ),
            "low": low,
            "high": high,
            "count": len(angles),
        }

    @rx.var(cache=True)
    def has_curve(self) -> bool:
        return bool(self._curve)

    @rx.var(cache=True)
    def curve_title(self) -> str:
        selected_row = next(
            (r for r in self._snapshot.rows if r.id == self.selected_id), None
        )
        return selected_row.name if selected_row else "no turbine selected"

    @rx.var(cache=True)
    def curve_note(self) -> str:
        curve = self._curve
        if not curve:
            return "select a turbine"
        return f"{curve['count']} points · farm power as this turbine yaws"

    @rx.var(cache=True)
    def curve_points(self) -> str:
        return str(self._curve.get("points", ""))

    @rx.var(cache=True)
    def curve_baseline_y(self) -> str:
        """The aligned baseline, as a dashed rule. Without it the curve has no
        zero and a shallow rise looks like a large one."""
        curve = self._curve
        _, _, _, bottom = geometry.CURVE_PLOT
        return f"{float(curve.get('baseline_y', bottom)):.1f}"

    @rx.var(cache=True)
    def curve_marker_opacity(self) -> str:
        return "1" if self._curve else "0"

    @rx.var(cache=True)
    def curve_optimum_x(self) -> str:
        return self._marker_coordinate("optimum", "x")

    @rx.var(cache=True)
    def curve_optimum_y(self) -> str:
        return self._marker_coordinate("optimum", "y")

    @rx.var(cache=True)
    def curve_current_x(self) -> str:
        return self._marker_coordinate("current", "x")

    @rx.var(cache=True)
    def curve_current_y(self) -> str:
        return self._marker_coordinate("current", "y")

    @rx.var(cache=True)
    def curve_optimum_label(self) -> str:
        curve = self._curve
        if not curve:
            return ""
        optimum: CurveMarker = curve["optimum"]  # type: ignore[assignment]
        return f"{fmt.degrees(optimum.angle)} · {fmt.f3(optimum.power_mw)} MW"

    @rx.var(cache=True)
    def curve_label_position(self) -> dict[str, str]:
        curve = self._curve
        if not curve:
            return {"left": "0%", "top": "0%", "transform": "none"}
        optimum: CurveMarker = curve["optimum"]  # type: ignore[assignment]
        left, top, transform = geometry.label_placement(optimum.x, optimum.y)
        return {"left": left, "top": top, "transform": transform}

    @rx.var(cache=True)
    def curve_power_max(self) -> str:
        curve = self._curve
        return fmt.f3(float(curve["high"])) if curve else "—"

    @rx.var(cache=True)
    def curve_power_min(self) -> str:
        curve = self._curve
        return fmt.f3(float(curve["low"])) if curve else "—"

    def _marker_coordinate(self, marker: str, axis: str) -> str:
        curve = self._curve
        if not curve:
            return "0"
        return f"{getattr(curve[marker], axis):.1f}"


class SearchState(WorkbenchState):
    """The search budget, and the reference optimum the advisor is scored against.

    Two methods, and the choice matters: exhaustive search is ground truth but
    only exists for up to three adjustable machines, while serial refine scales to
    sixteen and is near-optimal. The scorecard therefore has to name which one it
    measured against -- a captured percentage against a near-optimal reference is
    a different claim from one against the exact answer.
    """

    running: bool = False
    cancel_requested: bool = False
    progress: float = 0.0
    progress_note: str = ""

    result_angles: str = ""
    result_power: str = ""
    result_gain: str = ""
    result_gain_positive: bool = False
    result_elapsed: str = ""
    result_at_bound: bool = False
    result_method: str = ""

    # ------------------------------------------------------------------ budget

    @rx.var(cache=True)
    def yaw_step_label(self) -> str:
        return f"{fmt.fixed(self.yaw_step, 1).rstrip('0').rstrip('.')}{fmt.DEGREE_SIGN}"

    @rx.var(cache=True)
    def candidate_count(self) -> int:
        return candidate_total(len(self.adjustable_ids), self._constraints())

    @rx.var(cache=True)
    def candidate_count_label(self) -> str:
        return fmt.count(self.candidate_count)

    @rx.var(cache=True)
    def budget_over_ceiling(self) -> bool:
        return self.candidate_count > SEARCH_CANDIDATE_CEILING

    @rx.var(cache=True)
    def budget_chip(self) -> str:
        if self.budget_over_ceiling:
            return "over the ceiling"
        if self.candidate_count > _SLOW_BUT_FEASIBLE:
            return "slow but feasible"
        return "feasible"

    @rx.var(cache=True)
    def budget_colour(self) -> str:
        if self.budget_over_ceiling:
            return tk.STAT_CRIT
        if self.candidate_count > _SLOW_BUT_FEASIBLE:
            return tk.STAT_WARN
        return tk.STAT_GOOD

    @rx.var(cache=True)
    def budget_chip_border(self) -> str:
        return tk.STAT_CRIT if self.budget_over_ceiling else tk.RULE

    @rx.var(cache=True)
    def budget_over_text(self) -> str:
        return (
            f"{fmt.count(self.candidate_count)} candidates exceeds the "
            f"{fmt.count(SEARCH_CANDIDATE_CEILING)} ceiling. Three ways out:"
        )

    @rx.var(cache=True)
    def adjustable_chips(self) -> list[dict[str, str]]:
        chosen = set(self.adjustable_ids)
        return [
            {
                "id": str(row.id),
                "name": row.name,
                "border": tk.STEER if row.id in chosen else tk.RULE,
                "background": tk.STEER_WASH if row.id in chosen else tk.SURFACE_2,
                "colour": tk.STEER if row.id in chosen else tk.INK_3,
            }
            for row in self._snapshot.rows
        ]

    # ------------------------------------------------------------ presentation

    @rx.var(cache=True)
    def is_exhaustive(self) -> bool:
        return self.method == "exhaustive"

    @rx.var(cache=True)
    def method_blurb(self) -> str:
        return _REFERENCE_BLURBS[self.method]

    @rx.var(cache=True)
    def run_label(self) -> str:
        if self.running:
            return "Searching…"
        return "Run exhaustive search" if self.is_exhaustive else "Run serial refine"

    @rx.var(cache=True)
    def run_disabled(self) -> bool:
        """Exhaustive search past the ceiling is not slow, it is impossible."""
        return (
            self.running
            or not self.adjustable_ids
            or (self.is_exhaustive and self.budget_over_ceiling)
        )

    @rx.var(cache=True)
    def progress_percent(self) -> str:
        return f"{min(100.0, max(0.0, self.progress * 100.0)):.1f}%"

    @rx.var(cache=True)
    def has_result(self) -> bool:
        return bool(self.result_angles)

    @rx.var(cache=True)
    def bound_warning(self) -> str:
        return (
            f"The best angle found sits exactly on the ±"
            f"{fmt.fixed(DEFAULT_CONSTRAINTS.max_deg, 0)}{fmt.DEGREE_SIGN} load "
            f"limit, so the search was cut off there. The true optimum may lie "
            f"further out — this is not a plainly optimal answer."
        )

    # --------------------------------------------------------------- handlers

    @rx.event
    def set_step_index(self, value: float) -> None:
        self.step_index = int(value)
        self._clear_result()

    @rx.event
    def choose_method(self, method: str) -> None:
        self.method = method
        self._clear_result()

    @rx.event
    def toggle_adjustable(self, turbine_id: int) -> None:
        if turbine_id in self.adjustable_ids:
            self.adjustable_ids = [i for i in self.adjustable_ids if i != turbine_id]
        else:
            self.adjustable_ids = sorted([*self.adjustable_ids, turbine_id])
        self._clear_result()

    @rx.event
    def adjust_all(self) -> None:
        self.adjustable_ids = [t.id for t in self.turbines]
        self._clear_result()

    @rx.event
    def adjust_none(self) -> None:
        self.adjustable_ids = []
        self._clear_result()

    @rx.event
    def cancel_search(self) -> None:
        self.cancel_requested = True

    @rx.event
    def apply_result(self) -> None:
        """Put the reference optimum onto the farm.

        Deliberately explicit rather than automatic: the search reports an answer,
        and applying it is the researcher's decision. It also keeps the
        recommendation comparable -- the advisor is scored against the reference,
        not against whatever the farm drifted to.
        """
        if not self.reference_yaw:
            return
        self.turbines = [
            replace(turbine, yaw=angle)
            for turbine, angle in zip(self.turbines, self.reference_yaw, strict=False)
        ]
        self.control_epoch += 1

    def _clear_result(self) -> None:
        """A result belongs to the setup that produced it.

        Leaving it on screen after the step or the adjustable set changed would
        invite reading it as the answer to the new question.
        """
        self.result_angles = ""
        self.progress = 0.0
        self.progress_note = ""
        self.reference_yaw = []
        self.reference_gain_percent = 0.0
        self.reference_method = ""

    # ---------------------------------------------------------- the search run

    @rx.event(background=True)
    async def run_search(self):
        """Run the chosen search, reporting progress and honouring cancellation.

        The shape here is dictated by two Reflex rules. Mutation requires
        ``async with self``, and entering that block holds the token's state lock
        -- so every ordinary event, *including the cancel button*, queues behind
        it. That is why the blocks are tiny and why no arithmetic happens inside
        one.

        The work goes through ``rx.run_in_thread`` because numpy releases the GIL
        in its inner loops, so a chunk there does not stall the websocket even
        though the search shares this event loop.
        """
        async with self:
            if self.running:
                return
            plan = self._search_plan()
            if plan is None:
                return
            self.running = True
            self.cancel_requested = False
            self.progress = 0.0
            self.progress_note = ""
            self.result_angles = ""

        started = time.perf_counter()
        try:
            if plan["method"] == "serial":
                yaw = await rx.run_in_thread(plan["serial"])
                outcome = None
            else:
                steps = plan["exhaustive"]()
                outcome = None
                while True:
                    step = await rx.run_in_thread(lambda: next(steps, None))
                    if step is None:
                        break
                    if step.finished:
                        outcome = step.outcome
                        break
                    async with self:
                        if self.cancel_requested:
                            self._finish_cancelled()
                            return
                        self.progress = step.fraction
                        self.progress_note = (
                            f"{fmt.count(step.done)} / {fmt.count(step.total)} candidates"
                        )
                if outcome is None:
                    async with self:
                        self._finish_cancelled()
                    return
                yaw = outcome.yaw
        except SearchTooLargeError as error:
            async with self:
                self.running = False
                self.progress = 0.0
                self.progress_note = str(error)
            return

        elapsed = time.perf_counter() - started

        async with self:
            if self.cancel_requested:
                self._finish_cancelled()
                return
            self._record_result(yaw, elapsed, outcome)

    def _search_plan(self) -> dict[str, object] | None:
        """Snapshot everything the search needs, under the lock, before starting.

        The background task must not read state outside an ``async with`` block --
        what it holds there is a copy that another event may already have moved
        on from. So the inputs are frozen into plain values here.
        """
        adjustable_ids = list(self.adjustable_ids)
        if not adjustable_ids or not self.turbines:
            return None

        layout = self._layout()
        conditions = self._conditions()
        constraints = self._constraints()
        held = [t.yaw for t in self.turbines]
        positions = {t.id: i for i, t in enumerate(self.turbines)}
        indices = sorted(positions[i] for i in adjustable_ids if i in positions)
        if not indices:
            return None

        if self.method == "serial":
            optimiser = SerialRefineOptimiser(analytic, constraints, adjustable=indices)
            return {
                "method": "serial",
                "serial": lambda: optimiser.optimise(layout, conditions, held),
            }
        return {
            "method": "exhaustive",
            "exhaustive": lambda: run_exhaustive(
                analytic,
                layout,
                conditions,
                held,
                indices,
                constraints,
                SEARCH_CANDIDATE_CEILING,
                should_cancel=None,
            ),
        }

    def _finish_cancelled(self) -> None:
        self.running = False
        self.cancel_requested = False
        self.progress = 0.0
        self.progress_note = "cancelled"

    def _record_result(self, yaw, elapsed: float, outcome) -> None:
        """Turn the search result into the strings the panel renders.

        The power is re-simulated from the winning setting rather than taken from
        the search, so that what the card reports and what the farm would actually
        make come from the same call. It is the same discipline ``run_advisor``
        applies to an advisor's proposal: never present a predicted number as a
        measured one.
        """
        baseline_w = self._snapshot.baseline_mw * 1e6
        power_w = analytic.evaluate(self._layout(), self._conditions(), [yaw])[0].farm_power_w
        gain_percent = (power_w - baseline_w) / baseline_w * 100.0 if baseline_w > 0 else 0.0

        # Only the turbines the search was allowed to move are worth listing.
        adjustable = [
            (index, f"T{index}", yaw.angles[index])
            for index, turbine in enumerate(self.turbines)
            if turbine.id in set(self.adjustable_ids)
        ]

        self.result_angles = "  ".join(
            f"{name} {fmt.degrees(angle)}" for _, name, angle in adjustable
        )
        self.result_power = fmt.megawatts(power_w / 1e6)
        self.result_gain = fmt.signed_percent(gain_percent)
        self.result_gain_positive = gain_percent > 0
        self.result_elapsed = (
            f"{elapsed * 1000:.0f} ms" if elapsed < 1.0 else f"{elapsed:.2f} s"
        )
        self.result_method = "exhaustive" if self.method == "exhaustive" else "serial refine"
        self.result_at_bound = (
            outcome.at_bound
            if outcome is not None
            else any(
                DEFAULT_CONSTRAINTS.is_at_bound(angle, tolerance=1e-6)
                for _, _, angle in adjustable
            )
        )
        self.reference_yaw = list(yaw.angles)
        self.reference_gain_percent = gain_percent
        self.reference_method = self.result_method
        self.running = False
        self.progress = 1.0
        self.progress_note = ""


# The design's simulated latency band, in seconds. Real Groq round trips for this
# prompt measured in the same range, and the panel has to be legible at both ends:
# a spinner that never appears is as untested as one that never stops.
_THINKING_MIN_S = 1.2
_THINKING_MAX_S = 4.4
_FAILURE_AFTER_S = 2.6
_CORRECTION_EXTRA_S = 1.1
_TICK_S = 0.25

_ADVISOR_STAGES_BUSY = ("thinking", "correcting")


def unavailable_advisor_message(has_credentials: bool) -> str:
    """What to say when the advisor cannot be reached.

    A pure function rather than a branch inside the computed var, so both wordings
    are reachable in a test on any machine. The two situations are genuinely
    different and a single message would be false in one of them: with no key the
    reader needs to know how to get one, and with a key present the state can only
    have come from the scaffolding row.
    """
    if has_credentials:
        return (
            "A key is present, so this state is being forced from the "
            "scaffolding row below. Clear it to use the advisor again."
        )
    return (
        "Get a key at console.groq.com/keys and export it before launching. "
        "Everything else in the workbench works without it."
    )


class AdvisorState(WorkbenchState):
    """The LLM advisor panel: a recommendation, and how good it actually was.

    This is the panel the whole project exists for -- the README's question is
    whether a language model can give useful control advice, and the answer is the
    gap between this card and the reference optimum next to it.

    Six states, and five of them matter as much as the successful one. An advisor
    that fails, stalls, or has to be corrected is telling you something about its
    reliability, and a prototype that only ever renders the happy path has not
    been designed. The force-outcome row exists so all six are reachable.
    """

    forced_outcome: str = ForcedOutcome.NORMAL.value
    elapsed_s: float = 0.0
    cancel_advisor: bool = False
    failure_text: str = ""

    result_angles: str = ""
    result_power: str = ""
    result_gain: str = ""
    result_gain_positive: bool = False
    result_round_trip: str = ""
    result_objective: str = ""
    result_rationale: str = ""
    result_claim: str = ""
    result_corrected: bool = False

    # ----------------------------------------------------------------- states

    @rx.var(cache=True)
    def is_unavailable(self) -> bool:
        return self.forced_outcome == ForcedOutcome.UNAVAILABLE.value

    @rx.var(cache=True)
    def is_busy(self) -> bool:
        return self.advisor_stage in _ADVISOR_STAGES_BUSY

    @rx.var(cache=True)
    def is_correcting(self) -> bool:
        return self.advisor_stage == "correcting"

    @rx.var(cache=True)
    def has_failed(self) -> bool:
        return self.advisor_stage == "failed"

    @rx.var(cache=True)
    def has_recommendation(self) -> bool:
        return self.advisor_stage == "done"

    @rx.var(cache=True)
    def model_name(self) -> str:
        return STUB_MODEL_NAME

    @rx.var(cache=True)
    def unavailable_detail(self) -> str:
        """Accurate about *this* machine rather than generically apologetic."""
        return unavailable_advisor_message(HAS_GROQ_CREDENTIALS)

    @rx.var(cache=True)
    def ask_label(self) -> str:
        if self.is_busy:
            return "Asking the model…"
        return "Ask again" if self.has_recommendation else "Ask the advisor"

    @rx.var(cache=True)
    def stage_text(self) -> str:
        if self.is_correcting:
            return "Correcting an inadmissible angle"
        return "Waiting on the model"

    @rx.var(cache=True)
    def correction_note(self) -> str:
        return (
            "The model proposed an angle outside the load limit. It is being asked "
            "to revise, which roughly doubles the round trip."
        )

    @rx.var(cache=True)
    def elapsed_label(self) -> str:
        return f"{fmt.f1(self.elapsed_s)} s"

    @rx.var(cache=True)
    def claim_note(self) -> str:
        """Names the difference between a claim and a measurement.

        The model's estimate of its own gain is not evidence about the gain, and
        the design puts them side by side rather than choosing one.
        """
        return (
            f"Model's own estimate: {self.result_claim} — not measured. "
            f"The figures above are from the wake model."
        )

    @rx.var(cache=True)
    def force_options(self) -> list[dict[str, str]]:
        return [
            {
                "value": outcome.value,
                "label": outcome.value,
                "border": tk.STEER if self.forced_outcome == outcome.value else tk.RULE,
                "background": (
                    tk.STEER_WASH if self.forced_outcome == outcome.value else tk.SURFACE_2
                ),
                "colour": tk.STEER if self.forced_outcome == outcome.value else tk.INK_3,
            }
            for outcome in ForcedOutcome
        ]

    # -------------------------------------------------------------- scorecard

    @rx.var(cache=True)
    def scorecard_reference(self) -> str:
        """Names the reference that was actually used, not the one now selected.

        A captured percentage against a near-optimal reference is a different claim
        from one against the exact answer, so the label follows the measurement.
        """
        if self.reference_method:
            return self.reference_method
        return "exhaustive" if self.method == "exhaustive" else "serial refine"

    @rx.var(cache=True)
    def _scorecard(self) -> dict[str, float] | None:
        """Measured against whichever reference the search card produced.

        Both sides have to describe the same farm at the same operating point, so
        a stale reference is no reference at all -- the search card clears its
        result whenever the setup changes, and this returns nothing without one.
        """
        if not self.has_recommendation or not self.reference_yaw:
            return None

        reference_yaw = list(self.reference_yaw)
        advisor_yaw = list(self.advisor_yaw)
        if len(reference_yaw) != len(advisor_yaw):
            return None

        reference_gain = self.reference_gain_percent
        if reference_gain <= 0.0:
            # Nothing was available, so a non-losing answer is a full pass.
            captured = 100.0 if self.advisor_gain_percent >= 0.0 else 0.0
        else:
            captured = self.advisor_gain_percent / reference_gain * 100.0

        return {
            "captured": captured,
            "max_angle_error": max(
                (abs(a - r) for a, r in zip(advisor_yaw, reference_yaw, strict=True)),
                default=0.0,
            ),
        }

    @rx.var(cache=True)
    def has_scorecard(self) -> bool:
        return self._scorecard is not None

    @rx.var(cache=True)
    def captured_label(self) -> str:
        card = self._scorecard
        return fmt.percent(card["captured"] / 100.0) if card else ""

    @rx.var(cache=True)
    def captured_bar_width(self) -> str:
        card = self._scorecard
        if not card:
            return "0%"
        return f"{min(100.0, max(0.0, card['captured'])):.1f}%"

    @rx.var(cache=True)
    def captured_colour(self) -> str:
        card = self._scorecard
        if not card:
            return tk.INK_3
        captured = card["captured"]
        if captured >= 90.0:
            return tk.STAT_GOOD
        return tk.STAT_WARN if captured >= 50.0 else tk.STAT_CRIT

    @rx.var(cache=True)
    def angle_error_label(self) -> str:
        card = self._scorecard
        return f"{fmt.f1(card['max_angle_error'])}{fmt.DEGREE_SIGN}" if card else ""

    @rx.var(cache=True)
    def beat_baseline_label(self) -> str:
        return "yes" if self.advisor_gain_percent > 0.0 else "no"

    @rx.var(cache=True)
    def beat_baseline_colour(self) -> str:
        return tk.STAT_GOOD if self.advisor_gain_percent > 0.0 else tk.STAT_CRIT

    @rx.var(cache=True)
    def no_scorecard_note(self) -> str:
        return (
            f"Run the {self.scorecard_reference} optimum to score this "
            f"recommendation against it."
        )

    # ---------------------------------------------------------------- handlers

    @rx.event
    def force_outcome(self, outcome: str) -> None:
        """Pick which outcome the next call produces, and clear the last one.

        Leaving a successful result on screen while "failed" is selected would
        misrepresent both.
        """
        self.forced_outcome = outcome
        self.advisor_stage = "idle"
        self.failure_text = ""
        self.result_angles = ""

    @rx.event
    def cancel_request(self) -> None:
        self.cancel_advisor = True

    @rx.event
    def apply_recommendation(self) -> None:
        """Put the model's angles onto the farm.

        Explicit, like applying the reference optimum: a recommendation is a claim
        until someone acts on it, and the scorecard stays meaningful only while the
        farm and the reference describe the same operating point.
        """
        if not self.advisor_yaw:
            return
        self.turbines = [
            replace(turbine, yaw=angle)
            for turbine, angle in zip(self.turbines, self.advisor_yaw, strict=False)
        ]
        self.control_epoch += 1

    @rx.event(background=True)
    async def ask_advisor(self):
        """Ask the advisor, showing the stages a real round trip goes through.

        The latency is simulated here rather than inside the advisor, which stays
        synchronous and port-conforming so the real ``GroqYawAdvisor`` can replace
        it untouched. What is simulated is only *when* the answer arrives; the
        answer itself, and every number reported from it, comes from the wake model.
        """
        async with self:
            if self.is_busy or self.is_unavailable:
                return
            plan = self._advisor_plan()
            if plan is None:
                return
            self.advisor_stage = "thinking"
            self.elapsed_s = 0.0
            self.cancel_advisor = False
            self.failure_text = ""
            self.result_angles = ""

        started = time.perf_counter()
        wait_s: float = plan["wait_s"]
        correct_at: float | None = plan["correct_at"]

        # Tick the elapsed counter from inside this task rather than with an
        # interval-driven var, which would be a round trip per second per client.
        while True:
            await asyncio.sleep(_TICK_S)
            elapsed = time.perf_counter() - started
            async with self:
                if self.cancel_advisor:
                    self._reset_advisor()
                    return
                self.elapsed_s = elapsed
                if correct_at is not None and elapsed >= correct_at and self.advisor_stage == "thinking":
                    self.advisor_stage = "correcting"
            if elapsed >= wait_s:
                break

        try:
            recommendation = await rx.run_in_thread(plan["recommend"])
        except GroqAdvisorError as error:
            async with self:
                if self.cancel_advisor:
                    self._reset_advisor()
                    return
                self.advisor_stage = "failed"
                self.failure_text = (
                    f"{str(error).capitalize()}. The previous result, if any, is "
                    f"unchanged — nothing has been invented in its place."
                )
                self.elapsed_s = time.perf_counter() - started
            return

        async with self:
            if self.cancel_advisor:
                self._reset_advisor()
                return
            self._record_recommendation(
                recommendation, time.perf_counter() - started, correct_at is not None
            )

    def _advisor_plan(self) -> dict[str, object] | None:
        """Freeze the inputs and the timing before the task lets go of the lock."""
        if not self.turbines:
            return None

        outcome = ForcedOutcome(self.forced_outcome)
        layout = self._layout()
        conditions = self._conditions()
        constraints = self._constraints()
        positions = {t.id: i for i, t in enumerate(self.turbines)}
        indices = sorted(positions[i] for i in self.adjustable_ids if i in positions)
        if not indices:
            return None

        advisor = StubYawAdvisor(analytic, constraints, adjustable=indices, outcome=outcome)
        evaluation = analytic.evaluate(layout, conditions, [self._yaw()])[0]
        observation = build_observation(layout, evaluation, constraints)

        if outcome is ForcedOutcome.FAILED:
            wait_s = _FAILURE_AFTER_S
            correct_at = None
        else:
            wait_s = random.uniform(_THINKING_MIN_S, _THINKING_MAX_S)
            correct_at = wait_s if advisor.will_correct() else None
            if correct_at is not None:
                wait_s += _CORRECTION_EXTRA_S

        return {
            "wait_s": wait_s,
            "correct_at": correct_at,
            "advisor": advisor,
            "recommend": lambda: advisor.recommend(observation),
        }

    def _reset_advisor(self) -> None:
        self.advisor_stage = "idle"
        self.cancel_advisor = False
        self.elapsed_s = 0.0

    def _record_recommendation(self, recommendation, round_trip_s: float, corrected: bool) -> None:
        """Simulate the proposal, then report the measurement -- never the claim.

        The same rule ``run_advisor`` enforces in the application layer: an
        advisor's expected gain is an assertion, and the figure shown to the user
        has to come from the wake model.
        """
        layout = self._layout()
        conditions = self._conditions()
        power_w = analytic.evaluate(layout, conditions, [recommendation.yaw])[0].farm_power_w
        baseline_w = self._snapshot.baseline_mw * 1e6
        gain_percent = (power_w - baseline_w) / baseline_w * 100.0 if baseline_w > 0 else 0.0

        adjustable = set(self.adjustable_ids)
        self.result_angles = "  ".join(
            f"T{index} {fmt.degrees(recommendation.yaw.angles[index])}"
            for index, turbine in enumerate(self.turbines)
            if turbine.id in adjustable
        )
        self.result_power = fmt.megawatts(power_w / 1e6)
        self.result_gain = fmt.signed_percent(gain_percent)
        self.result_gain_positive = gain_percent > 0
        self.result_round_trip = (
            f"{round_trip_s:.2f} s" + (" (incl. correction)" if corrected else "")
        )
        self.result_objective = recommendation.expected_objective
        self.result_rationale = recommendation.rationale
        self.result_claim = fmt.signed_percent(
            StubYawAdvisor(analytic, seed=None).overstated_claim_percent(gain_percent), 1
        )
        self.result_corrected = corrected
        self.advisor_yaw = list(recommendation.yaw.angles)
        self.advisor_gain_percent = gain_percent
        self.advisor_stage = "done"


_HISTORY_LIMIT = 40
"""Kept runs. Enough to sweep a range by hand, bounded so the list stays scannable."""

_SOURCE_COLOURS = {
    "llm": tk.SERIES_LLM,
    "exhaustive": tk.SERIES_EXH,
    "serial refine": tk.SERIES_SR,
}


@dataclass(frozen=True, slots=True)
class RunRecord:
    """One kept run: the whole operating point, not just its headline number.

    Storing the layout and the conditions alongside the result is what makes runs
    comparable. A gain of +3.4 per cent means nothing without the wind that
    produced it, and a figure that cannot be reproduced is not evidence.
    """

    source: str
    wind_speed: float
    wind_direction: float
    turbulence: float
    turbine_count: int
    power_mw: float
    gain_percent: float
    captured_percent: float | None
    turbines: tuple[Turbine, ...]
    reference_method: str


class HistoryState(WorkbenchState):
    """Kept runs, restorable, and exportable as CSV.

    The instrument's output is a comparison across conditions, and a browser tab is
    not a lab notebook. Keeping a run freezes everything needed to reproduce it;
    the CSV is what leaves the tool and goes into a thesis.
    """

    entries: list[RunRecord] = rx.field(default_factory=list)

    @rx.var(cache=True)
    def has_entries(self) -> bool:
        return bool(self.entries)

    @rx.var(cache=True)
    def entry_views(self) -> list[dict[str, str]]:
        """Newest first, since the run you just kept is the one you want to see."""
        total = len(self.entries)
        return [
            {
                "index": str(position),
                "label": f"Run {total - position} · {entry.source}",
                "dot": _SOURCE_COLOURS.get(entry.source, tk.INK_3),
                "conditions": (
                    f"{fmt.f1(entry.wind_speed)} m/s · "
                    f"{fmt.f1(entry.wind_direction)}{fmt.DEGREE_SIGN}"
                ),
                "power": fmt.megawatts(entry.power_mw),
                "gain": fmt.signed_percent(entry.gain_percent),
                "gain_colour": (
                    tk.STAT_GOOD if entry.gain_percent > 0 else tk.INK_3
                ),
                "captured": (
                    ""
                    if entry.captured_percent is None
                    else f"{fmt.f1(entry.captured_percent)}% captured"
                ),
            }
            for position, entry in enumerate(self.entries)
        ]

    @rx.var(cache=True)
    def empty_note(self) -> str:
        return (
            "Nothing kept yet. A kept run stores the layout, the conditions, the "
            "advisor used and its scorecard, so runs stay comparable across "
            "conditions."
        )

    # ---------------------------------------------------------------- handlers

    @rx.event
    def keep_run(self) -> None:
        """Freeze the current farm and what produced it.

        The source is whichever advisor last answered, falling back to "manual"
        when the angles were set by hand -- a hand-tuned setting is a legitimate
        run and should be comparable with the others.
        """
        if not self.turbines:
            return

        snapshot = self._snapshot
        record = RunRecord(
            source=self._run_source(),
            wind_speed=self.wind_speed,
            wind_direction=self.wind_direction,
            turbulence=self.turbulence,
            turbine_count=len(self.turbines),
            power_mw=snapshot.farm_mw,
            gain_percent=snapshot.gain_percent,
            captured_percent=self._captured_percent(),
            turbines=tuple(self.turbines),
            reference_method=self.reference_method,
        )
        self.entries = [record, *self.entries][:_HISTORY_LIMIT]

    @rx.event
    def restore(self, position: int) -> None:
        """Put a kept run back on the bench, conditions and all."""
        if not 0 <= position < len(self.entries):
            return
        entry = self.entries[position]
        self.turbines = list(entry.turbines)
        self.wind_speed = entry.wind_speed
        self.wind_direction = entry.wind_direction
        self.turbulence = entry.turbulence
        self.selected_id = entry.turbines[0].id if entry.turbines else -1
        self.control_epoch += 1

    @rx.event
    def export_csv(self):
        """One row per run, oldest first, so the file reads in the order they happened.

        Deliberately plain: a wide table of primitives that opens in anything, with
        the conditions in it so a row is self-describing.
        """
        header = (
            "run,advisor,reference,wind_speed_ms,wind_direction_deg,"
            "turbulence_intensity,turbines,farm_power_mw,gain_percent,captured_percent"
        )
        lines = [header]
        for number, entry in enumerate(reversed(self.entries), start=1):
            captured = (
                "" if entry.captured_percent is None else f"{entry.captured_percent:.1f}"
            )
            lines.append(
                f"{number},{entry.source},{entry.reference_method},"
                f"{entry.wind_speed:.1f},{entry.wind_direction:.1f},"
                f"{entry.turbulence:.3f},{entry.turbine_count},"
                f"{entry.power_mw:.3f},{entry.gain_percent:.2f},{captured}"
            )
        return rx.download(
            data="\n".join(lines) + "\n",
            filename="wake-control-runs.csv",
        )

    def _run_source(self) -> str:
        if self.advisor_stage == "done":
            return "llm"
        if self.reference_method:
            return self.reference_method
        return "manual"

    def _captured_percent(self) -> float | None:
        """Only meaningful when a model answer and a reference describe this farm."""
        if self.advisor_stage != "done" or not self.reference_yaw:
            return None
        if self.reference_gain_percent <= 0.0:
            return 100.0 if self.advisor_gain_percent >= 0.0 else 0.0
        return self.advisor_gain_percent / self.reference_gain_percent * 100.0


class SweepState(WorkbenchState):
    """The second screen: advisor performance across a whole range of conditions.

    One reading is an anecdote. This is where the instrument's question gets an
    answer with a shape to it -- which directions steering is worth doing at, and
    whether the model's shortfall is steady or concentrated somewhere.

    The layout is held fixed and one condition is walked, because varying two at
    once produces a surface nobody can read off a chart.
    """

    axis: str = SweepAxis.DIRECTION.value
    running: bool = False
    cancel_sweep: bool = False
    progress: float = 0.0
    points: list[SweepPoint] = rx.field(default_factory=list)

    # ------------------------------------------------------------------- setup

    @rx.var(cache=True)
    def is_direction(self) -> bool:
        return self.axis == SweepAxis.DIRECTION.value

    @rx.var(cache=True)
    def range_label(self) -> str:
        if self.is_direction:
            low, high, _ = DIRECTION_RANGE
            return f"{low:.0f} – {high:.0f}{fmt.DEGREE_SIGN}"
        low, high, _ = SPEED_RANGE
        return f"{low:.1f} – {high:.1f} m/s"

    @rx.var(cache=True)
    def steps_label(self) -> str:
        if self.is_direction:
            _, _, step = DIRECTION_RANGE
            return f"{len(axis_values(SweepAxis.DIRECTION))} × {step:.0f}{fmt.DEGREE_SIGN}"
        _, _, step = SPEED_RANGE
        return f"{len(axis_values(SweepAxis.SPEED))} × {step:.1f} m/s"

    @rx.var(cache=True)
    def layout_label(self) -> str:
        return f"{len(self.turbines)} turbines"

    @rx.var(cache=True)
    def held_fixed_label(self) -> str:
        """What is *not* varying, since that is half of what defines the result."""
        turbulence = f"TI {fmt.fixed(self.turbulence, 3)}"
        if self.is_direction:
            return f"{fmt.f1(self.wind_speed)} m/s · {turbulence}"
        return f"{fmt.f1(self.wind_direction)}{fmt.DEGREE_SIGN} · {turbulence}"

    @rx.var(cache=True)
    def axis_caption(self) -> str:
        if self.is_direction:
            return "wind direction (degrees the wind comes FROM)"
        return "wind speed (m/s)"

    @rx.var(cache=True)
    def column_label(self) -> str:
        return "Direction" if self.is_direction else "Speed"

    @rx.var(cache=True)
    def run_label(self) -> str:
        return "Sweeping…" if self.running else "Run sweep"

    @rx.var(cache=True)
    def progress_note(self) -> str:
        total = len(axis_values(SweepAxis(self.axis)))
        return f"{len(self.points)} of {total} conditions solved"

    @rx.var(cache=True)
    def progress_percent(self) -> str:
        return f"{min(100.0, max(0.0, self.progress * 100.0)):.1f}%"

    @rx.var(cache=True)
    def has_points(self) -> bool:
        return bool(self.points)

    # ------------------------------------------------------------------- chart

    @rx.var(cache=True)
    def _chart(self) -> dict[str, object]:
        """Both series and the axis, mapped onto the chart's coordinates."""
        if not self.points:
            return {}

        axis = SweepAxis(self.axis)
        low, high, _ = DIRECTION_RANGE if axis is SweepAxis.DIRECTION else SPEED_RANGE
        gains = [p.reference_gain_percent for p in self.points] + [
            p.advisor_gain_percent for p in self.points
        ]
        # Zero has to be on the chart: the series measure gain *over* the aligned
        # baseline, and drawing them without it would leave the reader nothing to
        # judge against.
        gain_low, gain_high = geometry.series_within(gains, include_zero=True)
        padded_low, padded_high = geometry.pad_range(gain_low, gain_high, fraction=0.15, minimum_span=0.8)
        x_axis, y_axis = geometry.sweep_axes(low, high, padded_low, padded_high)

        return {
            "reference": geometry.polyline_points(
                (x_axis.to_view(p.value), y_axis.to_view(p.reference_gain_percent))
                for p in self.points
            ),
            "advisor": geometry.polyline_points(
                (x_axis.to_view(p.value), y_axis.to_view(p.advisor_gain_percent))
                for p in self.points
            ),
            "zero_y": y_axis.to_view(0.0),
            "low": padded_low,
            "high": padded_high,
            "ticks": [
                {
                    "left": geometry.to_percent(x_axis.to_view(value), geometry.SWEEP_VIEW[0]),
                    "label": (
                        f"{value:.0f}{fmt.DEGREE_SIGN}"
                        if axis is SweepAxis.DIRECTION
                        else fmt.f1(value)
                    ),
                }
                # Eight ticks divides both ranges into round numbers: 0 to 350 in
                # fifties, and 4.0 to 14.5 in clean halves. Seven would label the
                # direction axis 58, 117, 175 -- accurate and unreadable.
                for value in x_axis.ticks(8)
            ],
        }

    @rx.var(cache=True)
    def reference_points(self) -> str:
        return str(self._chart.get("reference", ""))

    @rx.var(cache=True)
    def advisor_points(self) -> str:
        return str(self._chart.get("advisor", ""))

    @rx.var(cache=True)
    def zero_line_y(self) -> str:
        chart = self._chart
        _, _, _, bottom = geometry.SWEEP_PLOT
        return f"{float(chart.get('zero_y', bottom)):.1f}"

    @rx.var(cache=True)
    def zero_label_top(self) -> str:
        chart = self._chart
        if not chart:
            return "50%"
        return geometry.to_percent(float(chart["zero_y"]), geometry.SWEEP_VIEW[1])

    @rx.var(cache=True)
    def zero_label_opacity(self) -> str:
        """Hidden when the zero line has been pushed against an edge, where its
        label would collide with the axis maximum."""
        chart = self._chart
        if not chart:
            return "0"
        _, _, top, bottom = geometry.SWEEP_PLOT
        y = float(chart["zero_y"])
        return "1" if top + 14 < y < bottom - 12 else "0"

    @rx.var(cache=True)
    def gain_max_label(self) -> str:
        chart = self._chart
        return f"{fmt.f1(float(chart['high']))}%" if chart else "—"

    @rx.var(cache=True)
    def gain_min_label(self) -> str:
        chart = self._chart
        return f"{fmt.f1(float(chart['low']))}%" if chart else "—"

    @rx.var(cache=True)
    def x_ticks(self) -> list[dict[str, str]]:
        chart = self._chart
        return list(chart.get("ticks", []))  # type: ignore[arg-type]

    @rx.var(cache=True)
    def finding_text(self) -> str:
        return sweep_finding(self.points, SweepAxis(self.axis))

    @rx.var(cache=True)
    def rows(self) -> list[dict[str, str]]:
        unit_suffix = fmt.DEGREE_SIGN if self.is_direction else " m/s"
        return [
            {
                "condition": f"{fmt.f1(point.value)}{unit_suffix}",
                "baseline": fmt.f3(point.baseline_mw),
                "reference": fmt.f3(point.reference_mw),
                "reference_gain": fmt.signed_percent(point.reference_gain_percent),
                "advisor_gain": fmt.signed_percent(point.advisor_gain_percent),
                "captured": (
                    "—"
                    if point.captured_fraction is None
                    else fmt.percent(point.captured_fraction)
                ),
                "captured_colour": (
                    tk.STAT_GOOD
                    if point.captured_fraction is not None
                    and point.captured_fraction > 0.8
                    else tk.INK_2
                ),
            }
            for point in self.points
        ]

    # ---------------------------------------------------------------- handlers

    @rx.event
    def choose_axis(self, axis: str) -> None:
        """Switching axis discards the series: it described a different question."""
        self.axis = axis
        self.points = []
        self.progress = 0.0

    @rx.event
    def cancel_run(self) -> None:
        self.cancel_sweep = True

    @rx.event(background=True)
    async def run(self):
        """Solve every condition, publishing the series as it grows."""
        async with self:
            if self.running or not self.turbines:
                return
            plan = self._sweep_plan()
            if plan is None:
                return
            self.running = True
            self.cancel_sweep = False
            self.points = []
            self.progress = 0.0

        steps = plan()
        while True:
            step = await rx.run_in_thread(lambda: next(steps, None))
            if step is None:
                break
            async with self:
                if self.cancel_sweep:
                    break
                self.points = list(step.points)
                self.progress = step.fraction

        async with self:
            self.running = False
            self.cancel_sweep = False

    def _sweep_plan(self):
        """Freeze the inputs before the task lets go of the lock.

        With no adjustable set the sweep uses every turbine: a sweep of nothing
        would be a chart of zeroes, and the more useful default is "what could this
        layout do".
        """
        layout = self._layout()
        conditions = self._conditions()
        positions = {t.id: i for i, t in enumerate(self.turbines)}
        indices = sorted(positions[i] for i in self.adjustable_ids if i in positions)
        if not indices:
            indices = list(range(len(self.turbines)))
        axis = SweepAxis(self.axis)
        return lambda: run_sweep(analytic, layout, conditions, axis, indices)
