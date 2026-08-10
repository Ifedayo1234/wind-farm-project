"""Running advisors and scoring them against ground truth."""

from __future__ import annotations

import pytest

from agentic_wind_farm.application.evaluation import (
    BaselineAdvisor,
    run_advisor,
    score_advisor,
)
from agentic_wind_farm.application.sweep_optimiser import SweepOptimiser
from agentic_wind_farm.domain.constraints import YawConstraints
from agentic_wind_farm.domain.models import (
    AtmosphericConditions,
    YawRecommendation,
    YawSettings,
)


class FixedAdvisor:
    """An advisor that always proposes the same angle, for controlled tests."""

    def __init__(self, angle: float, index: int = 0) -> None:
        self._angle = angle
        self._index = index

    def recommend(self, observation) -> YawRecommendation:
        return YawRecommendation(
            yaw=YawSettings.single(
                observation.layout.n_turbines,
                index=self._index,
                angle=self._angle,
            ),
            source="llm",
        )


class WrongLengthAdvisor:
    def recommend(self, observation) -> YawRecommendation:
        return YawRecommendation(yaw=YawSettings(angles=(1.0, 2.0, 3.0)))


def test_run_advisor_simulates_the_recommendation_it_is_given(
    simulator, layout, conditions
):
    """A gain is only ever reported after the wake model has verified it."""
    outcome = run_advisor(simulator, FixedAdvisor(20.0), layout, conditions)

    assert outcome.recommended.yaw.angles == (20.0, 0.0)
    assert outcome.baseline.yaw.is_aligned
    assert outcome.gain_percent > 0.0


def test_baseline_advisor_produces_no_gain(simulator, layout, conditions):
    outcome = run_advisor(simulator, BaselineAdvisor(), layout, conditions)

    assert outcome.recommended.yaw.is_aligned
    assert outcome.gain_w == pytest.approx(0.0)


def test_a_recommendation_of_the_wrong_length_is_rejected(
    simulator, layout, conditions
):
    with pytest.raises(ValueError, match="yaw angles"):
        run_advisor(simulator, WrongLengthAdvisor(), layout, conditions)


def test_a_recommendation_on_the_yaw_limit_is_flagged(
    simulator, layout, conditions
):
    outcome = run_advisor(simulator, FixedAdvisor(30.0), layout, conditions)

    assert outcome.optimum_at_bound


def test_matching_ground_truth_scores_a_full_capture(
    simulator, layout, conditions
):
    constraints = YawConstraints()
    sweep = SweepOptimiser(simulator, constraints=constraints, adjustable=(0,))
    ground_truth = run_advisor(simulator, sweep, layout, conditions, constraints)

    best_angle = ground_truth.recommendation.yaw.angles[0]
    candidate = run_advisor(
        simulator, FixedAdvisor(best_angle), layout, conditions, constraints
    )
    scorecard = score_advisor(candidate, ground_truth)

    assert scorecard.captured_fraction == pytest.approx(1.0)
    assert scorecard.max_angle_error == pytest.approx(0.0)
    assert scorecard.beat_baseline


def test_a_poor_recommendation_captures_only_part_of_the_gain(
    simulator, layout, conditions
):
    constraints = YawConstraints()
    sweep = SweepOptimiser(simulator, constraints=constraints, adjustable=(0,))
    ground_truth = run_advisor(simulator, sweep, layout, conditions, constraints)
    candidate = run_advisor(
        simulator, FixedAdvisor(5.0), layout, conditions, constraints
    )

    scorecard = score_advisor(candidate, ground_truth)

    assert 0.0 < scorecard.captured_fraction < 1.0
    assert scorecard.max_angle_error > 0.0


def test_advice_worse_than_doing_nothing_is_recorded_as_such(
    simulator, layout, conditions
):
    """Yawing the downstream turbine costs power and steers nothing.

    Nothing sits in turbine 1's wake, so misaligning it is pure cosine loss --
    exactly the mistake an advisor that has not understood the layout would
    make.
    """
    constraints = YawConstraints()
    sweep = SweepOptimiser(simulator, constraints=constraints, adjustable=(0,))
    ground_truth = run_advisor(simulator, sweep, layout, conditions, constraints)
    candidate = run_advisor(
        simulator,
        FixedAdvisor(25.0, index=1),
        layout,
        conditions,
        constraints,
    )

    scorecard = score_advisor(candidate, ground_truth)

    assert not scorecard.beat_baseline
    assert scorecard.captured_fraction < 0.0


def test_outcomes_from_different_operating_points_cannot_be_scored(
    simulator, layout, conditions
):
    first = run_advisor(simulator, FixedAdvisor(10.0), layout, conditions)
    other = run_advisor(
        simulator,
        FixedAdvisor(10.0),
        layout,
        AtmosphericConditions(wind_speed=12.0),
    )

    with pytest.raises(ValueError, match="operating points"):
        score_advisor(first, other)
