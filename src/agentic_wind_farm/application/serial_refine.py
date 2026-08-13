"""Serial refine: a near-optimal search that scales past three turbines.

Exhaustive search is exact and unusable beyond three adjustable machines -- the
candidate count is ``angles ** turbines``, so a fourth turbine at a one-degree
step takes the space from 227 thousand configurations to 13.8 million. This is the
standard alternative, and the one the UI specification lists as missing: refine one
turbine at a time with the others held, and go round again.

Two passes rather than one, because the turbines are coupled. Yawing the leading
machine changes what the second one should do, and a single pass would fix the
first angle before that was known. Two passes is where the returns flatten out for
a farm of this size.

It is near-optimal, not optimal: coordinate descent can settle in a local maximum
that no single-turbine change escapes. That is exactly why the workbench offers
both, and why the scorecard names which reference it scored against.

Implements :class:`~agentic_wind_farm.domain.ports.YawAdvisor`, so ``run_advisor``
and ``score_advisor`` work on it unchanged.
"""

from __future__ import annotations

from collections.abc import Sequence

from agentic_wind_farm.application.selection import best_candidate
from agentic_wind_farm.domain.constraints import YawConstraints
from agentic_wind_farm.domain.models import (
    AtmosphericConditions,
    FarmLayout,
    FarmObservation,
    YawRecommendation,
    YawSettings,
)
from agentic_wind_farm.domain.ports import WakeSimulator

DEFAULT_PASSES = 2


class SerialRefineOptimiser:
    """Coordinate descent over yaw angles, one turbine at a time."""

    def __init__(
        self,
        simulator: WakeSimulator,
        constraints: YawConstraints | None = None,
        adjustable: Sequence[int] | None = None,
        passes: int = DEFAULT_PASSES,
    ) -> None:
        """
        Args:
            simulator: the wake model to search against.
            constraints: admissible yaw range; defaults to +/-30 degrees.
            adjustable: turbine indices allowed to yaw. ``None`` means all.
            passes: sweeps over the adjustable set. One pass fixes each angle
                before it knows what the others will do.
        """
        if passes < 1:
            raise ValueError("serial refine needs at least one pass")
        self._simulator = simulator
        self._constraints = constraints or YawConstraints()
        self._adjustable = None if adjustable is None else tuple(adjustable)
        self._passes = passes

    @property
    def constraints(self) -> YawConstraints:
        return self._constraints

    def adjustable_indices(self, layout: FarmLayout) -> tuple[int, ...]:
        if self._adjustable is None:
            return tuple(range(layout.n_turbines))
        for index in self._adjustable:
            if not 0 <= index < layout.n_turbines:
                raise IndexError(
                    f"adjustable turbine {index} outside farm of {layout.n_turbines}"
                )
        return self._adjustable

    def candidates_evaluated(self, layout: FarmLayout) -> int:
        """How many settings this will price -- linear, not exponential.

        The whole point of the method: sixteen turbines at a one-degree step is
        1,952 evaluations here against a number with 28 digits exhaustively.
        """
        return (
            self._passes
            * len(self.adjustable_indices(layout))
            * len(self._constraints.candidates())
        )

    def optimise(
        self,
        layout: FarmLayout,
        conditions: AtmosphericConditions,
        held: Sequence[float] | None = None,
    ) -> YawSettings:
        """Refine the adjustable turbines, holding the rest where they are.

        ``held`` gives the starting angles; adjustable entries are overwritten,
        and any turbine outside the adjustable set keeps its angle. That matches
        what the control promises: optimise these, leave the others alone.
        """
        adjustable = self.adjustable_indices(layout)
        angles = list(held) if held is not None else [0.0] * layout.n_turbines
        if len(angles) != layout.n_turbines:
            raise ValueError(
                f"held has {len(angles)} angles for a farm of {layout.n_turbines}"
            )
        if not adjustable:
            return YawSettings(angles=tuple(angles))

        grid = self._constraints.candidates()

        for _ in range(self._passes):
            for index in adjustable:
                # One batched call per turbine: the whole grid for this machine,
                # every other angle held at its current value.
                batch = [
                    YawSettings(
                        angles=tuple(
                            angle if i == index else angles[i]
                            for i in range(layout.n_turbines)
                        )
                    )
                    for angle in grid
                ]
                results = self._simulator.evaluate(layout, conditions, batch)
                # The shared tie-break, not max(): on a symmetric farm the grid
                # ties and list order would make this disagree with the
                # exhaustive search about the sign.
                chosen = best_candidate(
                    [result.farm_power_w for result in results],
                    [(angle,) for angle in grid],
                )
                angles[index] = grid[chosen]

        return YawSettings(angles=tuple(angles))

    def recommend(self, observation: FarmObservation) -> YawRecommendation:
        """Refine from the observed setting, and say what was done."""
        layout = observation.layout
        adjustable = self.adjustable_indices(layout)
        yaw = self.optimise(
            layout, observation.conditions, observation.current.yaw.angles
        )

        targets = tuple(
            index for index in adjustable if yaw.angles[index] != 0.0
        )
        angles = ", ".join(
            f"turbine {index} at {yaw.angles[index]:.1f} deg" for index in adjustable
        )
        return YawRecommendation(
            yaw=yaw,
            target_turbines=targets,
            expected_objective=(
                f"Maximise total farm power by refining {len(adjustable)} "
                f"turbine(s) over {self._passes} passes."
            ),
            rationale=(
                f"Refined one turbine at a time, holding the others: {angles}. "
                f"Near-optimal rather than exact -- coordinate descent can settle "
                f"in a local maximum that no single-turbine change escapes."
            ),
            source="sweep",
        )
