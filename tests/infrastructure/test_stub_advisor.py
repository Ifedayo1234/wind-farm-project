"""The stand-in advisor.

Its job is not to be good. It is to be *plausibly imperfect*, so that the panel
built around it -- a scorecard measuring a shortfall, and three failure states --
has something real to render. A stub that returned the optimum would make the
scorecard read 100 per cent forever and the panel would never be exercised.
"""

from __future__ import annotations

import pytest

from agentic_wind_farm.application.observation import build_observation
from agentic_wind_farm.domain.constraints import YawConstraints
from agentic_wind_farm.domain.models import (
    AtmosphericConditions,
    FarmLayout,
    YawSettings,
)
from agentic_wind_farm.domain.ports import YawAdvisor
from agentic_wind_farm.infrastructure.analytic_simulator import AnalyticWakeSimulator
from agentic_wind_farm.infrastructure.groq_advisor import GroqAdvisorError
from agentic_wind_farm.infrastructure.stub_advisor import ForcedOutcome, StubYawAdvisor

ONE_DEGREE = YawConstraints(step_deg=1.0)


@pytest.fixture
def analytic() -> AnalyticWakeSimulator:
    return AnalyticWakeSimulator()


@pytest.fixture
def observation(analytic, layout: FarmLayout, conditions: AtmosphericConditions):
    evaluation = analytic.evaluate(layout, conditions, [YawSettings.zeros(2)])[0]
    return build_observation(layout, evaluation, ONE_DEGREE)


def test_it_satisfies_the_yaw_advisor_protocol(analytic) -> None:
    """So the real Groq advisor can replace it without touching the caller."""
    assert isinstance(StubYawAdvisor(analytic), YawAdvisor)


def test_it_reproduces_the_designs_documented_llm_case(
    analytic, layout: FarmLayout, conditions: AtmosphericConditions, observation
) -> None:
    """The specification records +25 degrees, 2.173 MW and +3.02 per cent.

    Matching it means the panel is developed against the same figures the design
    was drawn around.
    """
    advisor = StubYawAdvisor(analytic, ONE_DEGREE, adjustable=[0], seed=7)

    recommendation = advisor.recommend(observation)
    power = analytic.evaluate(layout, conditions, [recommendation.yaw])[0].farm_power_w

    assert recommendation.yaw.angles[0] == pytest.approx(25.0)
    assert power / 1e6 == pytest.approx(2.173, abs=0.001)


def test_it_lands_short_of_the_optimum_on_purpose(
    analytic, layout: FarmLayout, conditions: AtmosphericConditions, observation
) -> None:
    """A stub that found the optimum would make the scorecard meaningless."""
    advisor = StubYawAdvisor(analytic, ONE_DEGREE, adjustable=[0], seed=1)

    recommendation = advisor.recommend(observation)
    power = analytic.evaluate(layout, conditions, [recommendation.yaw])[0].farm_power_w

    assert power < 2.180e6  # the exhaustive optimum
    assert power > observation.current.farm_power_w  # but still worth having


def test_it_proposes_round_numbers(analytic, observation) -> None:
    """Models do. It is also what the rationale claims, so the two must agree."""
    advisor = StubYawAdvisor(analytic, ONE_DEGREE, adjustable=[0], seed=3)

    angle = advisor.recommend(observation).yaw.angles[0]

    assert angle % 5.0 == pytest.approx(0.0)


def test_it_marks_its_output_as_coming_from_a_model(analytic, observation) -> None:
    """``source`` is what keeps LLM and search results distinguishable once logged."""
    assert StubYawAdvisor(analytic, ONE_DEGREE).recommend(observation).source == "llm"


def test_it_claims_more_than_it_achieved(analytic) -> None:
    """The design shows the claim beside the measurement precisely to separate them.

    A stub whose claim matched reality would make that distinction invisible.
    """
    advisor = StubYawAdvisor(analytic, ONE_DEGREE, seed=5)

    assert advisor.overstated_claim_percent(3.0) > 3.0


def test_a_forced_failure_raises_the_real_exception_type(analytic, observation) -> None:
    """So the panel's error path is the one that will handle a real failure."""
    advisor = StubYawAdvisor(analytic, ONE_DEGREE, outcome=ForcedOutcome.FAILED)

    with pytest.raises(GroqAdvisorError, match="retries"):
        advisor.recommend(observation)


def test_a_forced_correction_always_corrects(analytic) -> None:
    """Otherwise the correcting stage appears about a quarter of the time, which is
    not often enough to design against."""
    advisor = StubYawAdvisor(analytic, ONE_DEGREE, outcome=ForcedOutcome.CORRECTING)

    assert all(advisor.will_correct() for _ in range(10))


def test_the_normal_outcome_corrects_only_sometimes(analytic) -> None:
    advisor = StubYawAdvisor(analytic, ONE_DEGREE, outcome=ForcedOutcome.NORMAL, seed=0)

    corrections = [advisor.will_correct() for _ in range(200)]

    assert 0 < sum(corrections) < 200


def test_the_recommendation_keeps_angles_inside_the_load_limit(
    analytic, observation
) -> None:
    """Rounding up to a multiple of five could otherwise push past 30 degrees."""
    advisor = StubYawAdvisor(analytic, ONE_DEGREE, seed=11)

    angles = advisor.recommend(observation).yaw.angles

    assert all(-30.0 <= angle <= 30.0 for angle in angles)


def test_turbines_outside_the_adjustable_set_are_left_alone(
    analytic, layout: FarmLayout, conditions: AtmosphericConditions
) -> None:
    evaluation = analytic.evaluate(
        layout, conditions, [YawSettings(angles=(0.0, 9.0))]
    )[0]
    observation = build_observation(layout, evaluation, ONE_DEGREE)

    recommendation = StubYawAdvisor(
        analytic, ONE_DEGREE, adjustable=[0]
    ).recommend(observation)

    assert recommendation.yaw.angles[1] == pytest.approx(9.0)


def test_a_farm_with_nothing_waked_is_advised_to_stay_aligned(
    analytic, conditions: AtmosphericConditions
) -> None:
    """And the rationale says why, rather than going quiet.

    "No angle" is a real recommendation here, not a failure to produce one.
    """
    side_by_side = FarmLayout(x=(0.0, 0.0), y=(0.0, 500.0))
    evaluation = analytic.evaluate(side_by_side, conditions, [YawSettings.zeros(2)])[0]
    observation = build_observation(side_by_side, evaluation, ONE_DEGREE)

    recommendation = StubYawAdvisor(analytic, ONE_DEGREE, seed=2).recommend(observation)

    assert recommendation.yaw.angles == pytest.approx((0.0, 0.0))
    assert recommendation.target_turbines == ()
    assert "left aligned" in recommendation.rationale


def test_the_rationale_names_the_machine_it_moved(analytic, observation) -> None:
    recommendation = StubYawAdvisor(
        analytic, ONE_DEGREE, adjustable=[0], seed=4
    ).recommend(observation)

    assert "T0" in recommendation.rationale
    assert "multiples of 5 degrees" in recommendation.rationale


def test_the_same_seed_gives_the_same_claim(analytic) -> None:
    """So a test or a screenshot can be reproduced."""
    first = StubYawAdvisor(analytic, seed=42).overstated_claim_percent(3.0)
    second = StubYawAdvisor(analytic, seed=42).overstated_claim_percent(3.0)

    assert first == pytest.approx(second)
