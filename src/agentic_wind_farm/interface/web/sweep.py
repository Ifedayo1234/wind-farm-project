"""Walking one condition across its range, solving the farm at every step.

A single operating point tells you what happened once. The question the instrument
exists to answer -- whether a model gives useful control advice -- is about
behaviour across conditions, and that is what this produces: how much gain is
available at each wind direction or speed, and how much of it the model finds.

Serial refine is the reference at every step, not exhaustive search. Exhaustive
search costs 226,981 evaluations at three adjustable turbines; across 36 directions
that is eight million, and the answer would arrive too late to be worth having.
Serial refine costs a few hundred per step. The chart's legend says which reference
it is, because the captured share means something different against each.

Reflex-free, like the exhaustive search, so the background handler is a loop that
forwards progress and this is directly testable.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from enum import StrEnum

from agentic_wind_farm.application.observation import build_observation
from agentic_wind_farm.application.serial_refine import SerialRefineOptimiser
from agentic_wind_farm.domain.constraints import YawConstraints
from agentic_wind_farm.domain.models import (
    AtmosphericConditions,
    FarmLayout,
    YawSettings,
)
from agentic_wind_farm.domain.ports import WakeSimulator
from agentic_wind_farm.infrastructure.stub_advisor import StubYawAdvisor

SWEEP_STEP_DEG = 5.0
"""Yaw resolution used inside a sweep.

Coarser than the workbench's default on purpose: a sweep solves the farm dozens of
times, and five degrees is well inside the noise of a real yaw controller anyway.
"""


class SweepAxis(StrEnum):
    DIRECTION = "direction"
    SPEED = "speed"


# The design's ranges. Direction covers the full compass; speed runs from just
# above cut-in to comfortably past rated, which is where steering stops mattering
# because the machines are already making everything they can.
DIRECTION_RANGE = (0.0, 350.0, 10.0)
SPEED_RANGE = (4.0, 14.5, 0.5)


@dataclass(frozen=True, slots=True)
class SweepPoint:
    """One condition, solved three ways: aligned, refined, and as advised."""

    value: float
    baseline_mw: float
    reference_mw: float
    advisor_mw: float

    @property
    def reference_gain_percent(self) -> float:
        if self.baseline_mw <= 0.0:
            return 0.0
        return (self.reference_mw - self.baseline_mw) / self.baseline_mw * 100.0

    @property
    def advisor_gain_percent(self) -> float:
        if self.baseline_mw <= 0.0:
            return 0.0
        return (self.advisor_mw - self.baseline_mw) / self.baseline_mw * 100.0

    @property
    def captured_fraction(self) -> float | None:
        """None when there was nothing to capture.

        Distinguished from zero deliberately: a direction where steering cannot
        help is not a direction where the model failed.
        """
        available = self.reference_gain_percent
        if abs(available) < 0.05:
            return None
        return self.advisor_gain_percent / available


@dataclass(frozen=True, slots=True)
class SweepStep:
    """Everything solved so far, so the chart can be drawn as it fills."""

    points: tuple[SweepPoint, ...]
    total: int

    @property
    def fraction(self) -> float:
        return len(self.points) / self.total if self.total else 1.0

    @property
    def finished(self) -> bool:
        return len(self.points) >= self.total


def axis_values(axis: SweepAxis) -> tuple[float, ...]:
    low, high, step = DIRECTION_RANGE if axis is SweepAxis.DIRECTION else SPEED_RANGE
    count = round((high - low) / step) + 1
    return tuple(round(low + i * step, 3) for i in range(count))


def run_sweep(
    simulator: WakeSimulator,
    layout: FarmLayout,
    conditions: AtmosphericConditions,
    axis: SweepAxis,
    adjustable: Sequence[int],
    should_cancel: Callable[[], bool] | None = None,
) -> Iterator[SweepStep]:
    """Solve each condition in turn, yielding the accumulated series.

    One step per condition, so the chart fills in visibly rather than appearing at
    the end -- which also means cancelling leaves a partial series that is still a
    real, if shorter, result.

    Both the reference and the advisor come from the same classes the workbench
    uses, so a point on this chart and a run on the other screen are the same
    measurement.
    """
    adjustable = tuple(adjustable)
    values = axis_values(axis)
    constraints = YawConstraints(min_deg=-30.0, max_deg=30.0, step_deg=SWEEP_STEP_DEG)
    reference = SerialRefineOptimiser(simulator, constraints, adjustable=adjustable)
    advisor = StubYawAdvisor(simulator, constraints, adjustable=adjustable, seed=0)
    aligned = YawSettings.zeros(layout.n_turbines)

    points: list[SweepPoint] = []
    for value in values:
        if should_cancel is not None and should_cancel():
            return

        at = (
            conditions.model_copy(update={"wind_direction": value})
            if axis is SweepAxis.DIRECTION
            else conditions.model_copy(update={"wind_speed": value})
        )

        baseline = simulator.evaluate(layout, at, [aligned])[0]
        refined = reference.optimise(layout, at, aligned.angles)
        observation = build_observation(layout, baseline, constraints)
        advised = advisor.recommend(observation).yaw

        refined_result, advised_result = simulator.evaluate(layout, at, [refined, advised])
        points.append(
            SweepPoint(
                value=value,
                baseline_mw=baseline.farm_power_mw,
                reference_mw=refined_result.farm_power_mw,
                advisor_mw=advised_result.farm_power_mw,
            )
        )
        yield SweepStep(points=tuple(points), total=len(values))


def finding(points: Sequence[SweepPoint], axis: SweepAxis) -> str:
    """The sentence a reader would otherwise have to work out from the chart.

    Two claims, because they are the two things a sweep is for: where steering is
    worth doing, and how much of it the model finds on average. The mean excludes
    conditions with nothing available -- averaging in a ratio whose denominator is
    zero would say more about the arithmetic than the advisor.
    """
    if not points:
        return ""

    best = max(points, key=lambda point: point.reference_gain_percent)
    captured = [
        point.captured_fraction
        for point in points
        if point.captured_fraction is not None
    ]
    unit = "°" if axis is SweepAxis.DIRECTION else " m/s"
    where = f"{best.value:.1f}{unit}"

    if not captured:
        return (
            f"Nothing to steer for across the {len(points)} conditions solved so "
            f"far: no machine sits downstream of another at any of them."
        )

    mean = sum(captured) / len(captured) * 100.0
    return (
        f"Steering pays most at {where}, where serial refine recovers "
        f"{best.reference_gain_percent:+.2f}% over the aligned baseline. Across the "
        f"{len(points)} conditions solved so far the LLM captures a mean "
        f"{mean:.1f}% of the available gain."
    )
