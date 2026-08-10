"""Exhaustive yaw search: the ground truth every other advisor is judged against.

This is the same brute-force idea as the original ``phd_wake_control.main``
script, with two differences. It issues a single batched call to the simulator
instead of one solver run per angle, and it refuses to start a search that is
too large rather than running for an unbounded length of time.
"""

from __future__ import annotations

import itertools
from collections.abc import Sequence

from agentic_wind_farm.domain.constraints import YawConstraints
from agentic_wind_farm.domain.models import (
    AtmosphericConditions,
    FarmEvaluation,
    FarmLayout,
    FarmObservation,
    YawRecommendation,
    YawSettings,
)
from agentic_wind_farm.domain.ports import WakeSimulator

DEFAULT_MAX_CANDIDATES = 5_000


class SearchTooLargeError(ValueError):
    """Raised when the requested sweep exceeds the candidate ceiling."""


class SweepOptimiser:
    """Evaluates every admissible yaw combination and keeps the best.

    Implements the :class:`~agentic_wind_farm.domain.ports.YawAdvisor` protocol,
    so it is interchangeable with the LLM advisor at the call site.
    """

    def __init__(
        self,
        simulator: WakeSimulator,
        constraints: YawConstraints | None = None,
        adjustable: Sequence[int] | None = None,
        max_candidates: int = DEFAULT_MAX_CANDIDATES,
    ) -> None:
        """
        Args:
            simulator: the wake model to search against.
            constraints: admissible yaw range; defaults to +/-30 degrees.
            adjustable: turbine indices allowed to yaw. ``None`` means all of
                them. Passing ``(0,)`` reproduces the original script, which
                only ever yawed the upstream machine.
            max_candidates: refuse searches larger than this.
        """
        self._simulator = simulator
        self._constraints = constraints or YawConstraints()
        self._adjustable = None if adjustable is None else tuple(adjustable)
        self._max_candidates = max_candidates

    @property
    def constraints(self) -> YawConstraints:
        return self._constraints

    def adjustable_indices(self, layout: FarmLayout) -> tuple[int, ...]:
        if self._adjustable is None:
            return tuple(range(layout.n_turbines))
        for index in self._adjustable:
            if not 0 <= index < layout.n_turbines:
                raise IndexError(
                    f"adjustable turbine {index} outside farm of "
                    f"{layout.n_turbines}"
                )
        return self._adjustable

    def candidates(self, layout: FarmLayout) -> list[YawSettings]:
        """Every yaw configuration the search will evaluate."""
        adjustable = self.adjustable_indices(layout)
        angles = self._constraints.candidates()
        total = len(angles) ** len(adjustable)

        if total > self._max_candidates:
            raise SearchTooLargeError(
                f"sweep would evaluate {total:,} configurations "
                f"({len(angles)} angles across {len(adjustable)} adjustable "
                f"turbines), above the ceiling of {self._max_candidates:,}. "
                f"Increase step_deg, reduce the adjustable turbines, or raise "
                f"max_candidates."
            )

        settings: list[YawSettings] = []
        for combination in itertools.product(angles, repeat=len(adjustable)):
            values = [0.0] * layout.n_turbines
            for turbine_index, angle in zip(adjustable, combination, strict=True):
                values[turbine_index] = angle
            settings.append(YawSettings(angles=tuple(values)))
        return settings

    def search(
        self,
        layout: FarmLayout,
        conditions: AtmosphericConditions,
    ) -> tuple[FarmEvaluation, list[FarmEvaluation]]:
        """Evaluate the whole candidate set, returning the best and all results."""
        candidates = self.candidates(layout)
        results = self._simulator.evaluate(layout, conditions, candidates)
        if not results:
            raise RuntimeError("simulator returned no results for the sweep")
        best = max(results, key=lambda evaluation: evaluation.farm_power_w)
        return best, results

    def recommend(self, observation: FarmObservation) -> YawRecommendation:
        """Search for the farm power maximum at the observed conditions."""
        best, results = self.search(observation.layout, observation.conditions)
        adjustable = self.adjustable_indices(observation.layout)

        targets = tuple(
            index for index in adjustable if best.yaw.angles[index] != 0.0
        )
        baseline = observation.current.farm_power_mw
        angles = ", ".join(
            f"turbine {i} at {best.yaw.angles[i]:.1f} deg" for i in adjustable
        )

        return YawRecommendation(
            yaw=best.yaw,
            target_turbines=targets,
            expected_objective=(
                f"Maximise total farm power: {baseline:.3f} MW observed, "
                f"{best.farm_power_mw:.3f} MW predicted."
            ),
            rationale=(
                f"Exhaustive search over {len(results):,} yaw configurations "
                f"at {observation.conditions.wind_speed:.1f} m/s and "
                f"{observation.conditions.wind_direction:.0f} deg. "
                f"Best configuration: {angles}."
            ),
            source="sweep",
        )

    def optimum_at_bound(
        self,
        layout: FarmLayout,
        recommendation: YawRecommendation,
    ) -> bool:
        """True when the winning configuration sits on the yaw limit.

        A result on the boundary means the search was clipped and the true
        optimum may lie beyond the admissible range, so it should not be
        presented as unqualifiedly optimal.
        """
        return any(
            self._constraints.is_at_bound(recommendation.yaw.angles[index])
            for index in self.adjustable_indices(layout)
        )
