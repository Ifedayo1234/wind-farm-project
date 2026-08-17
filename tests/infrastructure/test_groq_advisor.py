"""The Groq advisor, driven by Pydantic AI's FunctionModel.

No API key, no network: ``FunctionModel`` stands in for the LLM and returns
whatever tool call the test dictates, so the agent's schema enforcement,
output validation and retry behaviour can all be exercised deterministically.

``scripted_model`` and ``proposal`` are factory fixtures from the root conftest,
shared with the web tests, which now drive this same advisor.
"""

from __future__ import annotations

import asyncio

import pytest
from pydantic_ai.models.function import FunctionModel

from agentic_wind_farm.application.evaluation import evaluate_baseline
from agentic_wind_farm.application.observation import build_observation
from agentic_wind_farm.domain.constraints import YawConstraints
from agentic_wind_farm.infrastructure.config import (
    MissingCredentialsError,
    Settings,
)
from agentic_wind_farm.infrastructure.groq_advisor import (
    GroqAdvisorError,
    GroqYawAdvisor,
    YawProposal,
)


def _settings(**overrides) -> Settings:
    defaults = {
        "groq_api_key": "test-key",
        "groq_model": "test-model",
        "groq_max_retries": 1,
    }
    return Settings(**(defaults | overrides))


@pytest.fixture
def observation(simulator, layout, conditions):
    baseline = evaluate_baseline(simulator, layout, conditions)
    return build_observation(layout, baseline)



def _advisor(model: FunctionModel, **kwargs) -> GroqYawAdvisor:
    return GroqYawAdvisor(model=model, settings=_settings(), **kwargs)


def test_a_valid_proposal_becomes_a_recommendation(
    observation, scripted_model, proposal
):
    advisor = _advisor(scripted_model(proposal([21.0, 0.0])))

    recommendation = advisor.recommend(observation)

    assert recommendation.yaw.angles == (21.0, 0.0)
    assert recommendation.source == "llm"
    assert recommendation.target_turbines == (0,)
    assert recommendation.rationale == "Deflect the wake."


def test_the_output_type_is_what_the_agent_is_asked_for():
    """The JSON contract is derived from the model, not written in prose."""
    schema = YawProposal.model_json_schema()

    assert schema["properties"]["yaw_angles"]["type"] == "array"
    assert "yaw_angles" in schema["required"]
    assert "index order" in schema["properties"]["yaw_angles"]["description"]


def test_angles_beyond_the_structural_limit_are_sent_back_for_correction(
    observation, scripted_model, proposal
):
    """An inadmissible angle must be corrected by the model, not clamped.

    Silently clamping 85 degrees to the 30 degree limit would turn a nonsense
    recommendation into the optimal one and inflate the advisor's score.
    """
    model = scripted_model(proposal([85.0, 0.0]), proposal([28.0, 0.0]))
    advisor = _advisor(
        model, constraints=YawConstraints(min_deg=-30.0, max_deg=30.0)
    )

    recommendation = advisor.recommend(observation)

    assert recommendation.yaw.angles == (28.0, 0.0)
    assert len(model.seen_messages) == 2, "expected one corrective retry"


def test_the_correction_names_the_permitted_range(
    observation, scripted_model, proposal
):
    model = scripted_model(proposal([85.0, 0.0]), proposal([28.0, 0.0]))
    advisor = _advisor(
        model, constraints=YawConstraints(min_deg=-30.0, max_deg=30.0)
    )

    advisor.recommend(observation)

    retry_prompt = str(model.seen_messages[1][-1])
    assert "outside the permitted yaw range" in retry_prompt
    assert "85.0" in retry_prompt


def test_the_wrong_number_of_angles_is_sent_back_for_correction(
    observation, scripted_model, proposal
):
    model = scripted_model(proposal([10.0, 0.0, 5.0]), proposal([12.0, 0.0]))
    advisor = _advisor(model)

    recommendation = advisor.recommend(observation)

    assert recommendation.yaw.angles == (12.0, 0.0)
    retry_prompt = str(model.seen_messages[1][-1])
    assert "3 yaw angles" in retry_prompt
    assert "2 turbines" in retry_prompt


def test_persistent_failure_raises_rather_than_inventing_an_answer(
    observation, scripted_model, proposal
):
    advisor = _advisor(
        scripted_model(proposal([85.0, 0.0]), proposal([90.0, 0.0]))
    )

    with pytest.raises(GroqAdvisorError, match="valid recommendation"):
        advisor.recommend(observation)


def test_out_of_range_target_indices_are_dropped(
    observation, scripted_model, proposal
):
    advisor = _advisor(
        scripted_model(proposal([20.0, 0.0], target_turbines=[0, 9]))
    )

    assert advisor.recommend(observation).target_turbines == (0,)


def test_the_prompt_contains_the_observation_the_user_is_shown(
    observation, scripted_model, proposal
):
    model = scripted_model(proposal([20.0, 0.0]))
    advisor = _advisor(model)

    advisor.recommend(observation)

    prompt = str(model.seen_messages[0][-1])
    assert "Total farm power" in prompt
    assert "wake loss" in prompt
    assert "Turbine 0" in prompt


def test_the_agent_is_given_the_wake_steering_instructions(
    observation, scripted_model, proposal
):
    model = scripted_model(proposal([20.0, 0.0]))
    advisor = _advisor(model)

    advisor.recommend(observation)

    instructions = model.seen_info[0].instructions
    assert "wake steering" in str(instructions)
    assert "yaw limits" in str(instructions)


def test_a_model_error_is_reported_as_an_advisor_failure(observation):
    from pydantic_ai.exceptions import ModelHTTPError

    def explode(messages, info):
        raise ModelHTTPError(status_code=503, model_name="test-model")

    advisor = _advisor(FunctionModel(explode))

    with pytest.raises(GroqAdvisorError, match="Groq API call failed"):
        advisor.recommend(observation)


def test_a_missing_api_key_is_reported_clearly():
    with pytest.raises(MissingCredentialsError, match="GROQ_API_KEY"):
        Settings(groq_api_key="").require_groq_api_key()


# ---------------------------------------------------------------------------
# The model's own estimate
# ---------------------------------------------------------------------------


def test_the_models_estimate_is_carried_through_untouched(
    observation, scripted_model, proposal
):
    """It is the model's claim, so it is reported as given -- not adjusted."""
    advisor = _advisor(
        scripted_model(proposal([20.0, 0.0], expected_gain_percent=4.5))
    )

    assert advisor.recommend(observation).expected_gain_percent == 4.5


def test_a_model_that_offers_no_estimate_claims_nothing(
    observation, scripted_model, proposal
):
    """Absent is not zero. A zero would be a claim the model never made."""
    advisor = _advisor(scripted_model(proposal([20.0, 0.0])))

    assert advisor.recommend(observation).expected_gain_percent is None


def test_the_estimate_is_asked_for_as_a_claim_not_a_result(
    observation, scripted_model, proposal
):
    model = scripted_model(proposal([20.0, 0.0]))
    _advisor(model).recommend(observation)

    instructions = str(model.seen_info[0].instructions)
    assert "your own estimate" in instructions.lower()


# ---------------------------------------------------------------------------
# Reporting a correction while it happens
# ---------------------------------------------------------------------------


def test_a_correction_is_announced_before_it_is_asked_for(
    observation, scripted_model, proposal
):
    """The caller has to be able to show a retry while it is still in flight.

    Without this the correction is invisible: it happens inside the agent's own
    loop and only the answer that finally passed ever comes back.
    """
    reasons: list[str] = []
    advisor = _advisor(
        scripted_model(proposal([85.0, 0.0]), proposal([28.0, 0.0])),
        constraints=YawConstraints(min_deg=-30.0, max_deg=30.0),
    )

    advisor.recommend(observation, on_retry=reasons.append)

    assert len(reasons) == 1
    assert "outside the permitted yaw range" in reasons[0]


def test_a_miscounted_answer_is_announced_too(
    observation, scripted_model, proposal
):
    reasons: list[str] = []
    advisor = _advisor(scripted_model(proposal([1.0, 2.0, 3.0]), proposal([12.0, 0.0])))

    advisor.recommend(observation, on_retry=reasons.append)

    assert len(reasons) == 1
    assert "3 yaw angles" in reasons[0]


def test_an_answer_that_passes_first_time_announces_nothing(
    observation, scripted_model, proposal
):
    reasons: list[str] = []
    advisor = _advisor(scripted_model(proposal([20.0, 0.0])))

    advisor.recommend(observation, on_retry=reasons.append)

    assert reasons == []


def test_the_advisor_names_the_model_it_is_configured_with(scripted_model, proposal):
    assert _advisor(scripted_model(proposal([0.0, 0.0]))).model_name == "test-model"


# ---------------------------------------------------------------------------
# Awaiting rather than blocking
# ---------------------------------------------------------------------------
#
# No caller in the app awaits the advisor today -- the workbench asks one question
# at a time and blocks on it in a worker thread. The async path exists for callers
# that ask many at once, and is kept covered so that it is a working capability
# rather than an untested one.


def test_the_awaited_advisor_gives_the_same_answer(
    observation, scripted_model, proposal
):
    advisor = _advisor(
        scripted_model(proposal([21.0, 0.0], expected_gain_percent=2.5))
    )

    recommendation = asyncio.run(advisor.recommend_async(observation))

    assert recommendation.yaw.angles == (21.0, 0.0)
    assert recommendation.source == "llm"
    assert recommendation.expected_gain_percent == 2.5


def test_the_awaited_advisor_corrects_and_reports_the_same_way(
    observation, scripted_model, proposal
):
    """Same output validator, same retry budget, same announcement."""
    reasons: list[str] = []
    advisor = _advisor(
        scripted_model(proposal([85.0, 0.0]), proposal([28.0, 0.0])),
        constraints=YawConstraints(min_deg=-30.0, max_deg=30.0),
    )

    recommendation = asyncio.run(
        advisor.recommend_async(observation, on_retry=reasons.append)
    )

    assert recommendation.yaw.angles == (28.0, 0.0)
    assert len(reasons) == 1


def test_the_awaited_advisor_raises_the_same_failure(
    observation, scripted_model, proposal
):
    advisor = _advisor(
        scripted_model(proposal([85.0, 0.0]), proposal([90.0, 0.0]))
    )

    with pytest.raises(GroqAdvisorError, match="valid recommendation"):
        asyncio.run(advisor.recommend_async(observation))
