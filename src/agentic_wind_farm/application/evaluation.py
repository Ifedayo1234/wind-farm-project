"""Running an advisor, and scoring one advisor against another.

The scorecard is the research instrument the README's central question depends
on: it turns "can an LLM provide useful control guidance?" into a number, by
measuring how much of the achievable gain a recommendation actually captures.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict

from agentic_wind_farm.application.observation import build_observation
from agentic_wind_farm.domain.constraints import YawConstraints
from agentic_wind_farm.domain.models import (
    AtmosphericConditions,
    FarmEvaluation,
    FarmLayout,
    FarmObservation,
    OptimisationOutcome,
    YawRecommendation,
    YawSettings,
)
from agentic_wind_farm.domain.ports import WakeSimulator, YawAdvisor


class AdvisorScorecard(BaseModel):
    """How an advisor's recommendation compares with ground truth."""

    model_config = ConfigDict(frozen=True)

    advisor: str
    advisor_gain_percent: float
    optimal_gain_percent: float
    angle_errors: tuple[float, ...]
    beat_baseline: bool

    @property
    def captured_fraction(self) -> float:
        """Share of the achievable gain that the advisor actually realised.

        1.0 means it matched the exhaustive search. Values above 1.0 are not
        possible when the sweep is a true exhaustive search over the same
        constraints; below zero means the advice was worse than doing nothing.
        """
        if self.optimal_gain_percent <= 0.0:
            # No gain was available, so any non-negative result is a full pass.
            return 1.0 if self.advisor_gain_percent >= 0.0 else 0.0
        return self.advisor_gain_percent / self.optimal_gain_percent

    @property
    def captured_percent(self) -> float:
        return self.captured_fraction * 100.0

    @property
    def max_angle_error(self) -> float:
        return max((abs(error) for error in self.angle_errors), default=0.0)


def evaluate_baseline(
    simulator: WakeSimulator,
    layout: FarmLayout,
    conditions: AtmosphericConditions,
) -> FarmEvaluation:
    """Simulate the farm with every rotor aligned to the wind."""
    aligned = YawSettings.zeros(layout.n_turbines)
    return simulator.evaluate(layout, conditions, [aligned])[0]


def run_advisor(
    simulator: WakeSimulator,
    advisor: YawAdvisor,
    layout: FarmLayout,
    conditions: AtmosphericConditions,
    constraints: YawConstraints | None = None,
) -> OptimisationOutcome:
    """Observe, advise, then verify the advice against the wake model.

    Identical for the sweep and the LLM, which is the point of the shared port:
    the recommendation is always simulated before it is believed, so an
    advisor cannot assert a gain it did not achieve.
    """
    constraints = constraints or YawConstraints()

    baseline = evaluate_baseline(simulator, layout, conditions)
    observation = build_observation(layout, baseline, constraints)
    recommendation = advisor.recommend(observation)

    if not recommendation.yaw.matches(layout):
        raise ValueError(
            f"advisor proposed {len(recommendation.yaw.angles)} yaw angles "
            f"for a farm of {layout.n_turbines} turbines"
        )

    recommended = simulator.evaluate(layout, conditions, [recommendation.yaw])[0]
    at_bound = any(
        constraints.is_at_bound(angle) for angle in recommendation.yaw.angles
    )

    return OptimisationOutcome(
        baseline=baseline,
        recommended=recommended,
        recommendation=recommendation,
        optimum_at_bound=at_bound,
    )


def score_advisor(
    candidate: OptimisationOutcome,
    ground_truth: OptimisationOutcome,
) -> AdvisorScorecard:
    """Measure a candidate outcome against an exhaustive-search outcome.

    Both outcomes must come from the same layout and operating point, and both
    recommendations must already have been simulated -- which
    :func:`run_advisor` guarantees.
    """
    candidate_angles = candidate.recommendation.yaw.angles
    truth_angles = ground_truth.recommendation.yaw.angles

    if len(candidate_angles) != len(truth_angles):
        raise ValueError(
            "cannot score recommendations covering different turbine counts"
        )
    if candidate.baseline.conditions != ground_truth.baseline.conditions:
        raise ValueError("cannot score outcomes from different operating points")

    return AdvisorScorecard(
        advisor=candidate.recommendation.source,
        advisor_gain_percent=candidate.gain_percent,
        optimal_gain_percent=ground_truth.gain_percent,
        angle_errors=tuple(
            candidate_angle - truth_angle
            for candidate_angle, truth_angle in zip(
                candidate_angles, truth_angles, strict=True
            )
        ),
        beat_baseline=candidate.gain_w > 0.0,
    )



class BaselineAdvisor:
    """An advisor that never yaws.

    Useful as a control in comparisons: any advisor that cannot beat it is
    providing no value.
    """

    def recommend(self, observation: FarmObservation) -> YawRecommendation:
        return YawRecommendation(
            yaw=YawSettings.zeros(observation.layout.n_turbines),
            expected_objective="Leave every rotor aligned with the wind.",
            rationale="Control case: no wake steering applied.",
            source="baseline",
        )
