"""The Groq advisor, driven by Pydantic AI's FunctionModel.

No API key, no network: ``FunctionModel`` stands in for the LLM and returns
whatever tool call the test dictates, so the agent's schema enforcement,
output validation and retry behaviour can all be exercised deterministically.
"""

from __future__ import annotations

import pytest
from pydantic_ai.messages import ModelMessage, ModelResponse, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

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


def scripted_model(*proposals: dict) -> FunctionModel:
    """A model that returns each proposal in turn on successive attempts."""
    replies = list(proposals)
    seen: list[list[ModelMessage]] = []
    seen_info: list[AgentInfo] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        seen.append(messages)
        seen_info.append(info)
        payload = replies.pop(0) if replies else proposals[-1]
        return ModelResponse(
            parts=[ToolCallPart(info.output_tools[0].name, payload)]
        )

    model = FunctionModel(respond)
    model.seen_messages = seen  # type: ignore[attr-defined]
    model.seen_info = seen_info  # type: ignore[attr-defined]
    return model


def proposal(angles: list[float], **extra) -> dict:
    return {
        "yaw_angles": angles,
        "target_turbines": extra.get("target_turbines", [0]),
        "expected_objective": extra.get("expected_objective", "More power."),
        "rationale": extra.get("rationale", "Deflect the wake."),
    }


@pytest.fixture
def observation(simulator, layout, conditions):
    baseline = evaluate_baseline(simulator, layout, conditions)
    return build_observation(layout, baseline)


def _advisor(model: FunctionModel, **kwargs) -> GroqYawAdvisor:
    return GroqYawAdvisor(model=model, settings=_settings(), **kwargs)


def test_a_valid_proposal_becomes_a_recommendation(observation):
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
    observation,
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


def test_the_correction_names_the_permitted_range(observation):
    model = scripted_model(proposal([85.0, 0.0]), proposal([28.0, 0.0]))
    advisor = _advisor(
        model, constraints=YawConstraints(min_deg=-30.0, max_deg=30.0)
    )

    advisor.recommend(observation)

    retry_prompt = str(model.seen_messages[1][-1])
    assert "outside the permitted yaw range" in retry_prompt
    assert "85.0" in retry_prompt


def test_the_wrong_number_of_angles_is_sent_back_for_correction(observation):
    model = scripted_model(proposal([10.0, 0.0, 5.0]), proposal([12.0, 0.0]))
    advisor = _advisor(model)

    recommendation = advisor.recommend(observation)

    assert recommendation.yaw.angles == (12.0, 0.0)
    retry_prompt = str(model.seen_messages[1][-1])
    assert "3 yaw angles" in retry_prompt
    assert "2 turbines" in retry_prompt


def test_persistent_failure_raises_rather_than_inventing_an_answer(observation):
    advisor = _advisor(
        scripted_model(proposal([85.0, 0.0]), proposal([90.0, 0.0]))
    )

    with pytest.raises(GroqAdvisorError, match="valid recommendation"):
        advisor.recommend(observation)


def test_out_of_range_target_indices_are_dropped(observation):
    advisor = _advisor(
        scripted_model(proposal([20.0, 0.0], target_turbines=[0, 9]))
    )

    assert advisor.recommend(observation).target_turbines == (0,)


def test_the_prompt_contains_the_observation_the_user_is_shown(observation):
    model = scripted_model(proposal([20.0, 0.0]))
    advisor = _advisor(model)

    advisor.recommend(observation)

    prompt = str(model.seen_messages[0][-1])
    assert "Total farm power" in prompt
    assert "wake loss" in prompt
    assert "Turbine 0" in prompt


def test_the_agent_is_given_the_wake_steering_instructions(observation):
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
