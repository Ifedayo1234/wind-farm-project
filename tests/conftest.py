"""Shared fixtures.

The fake simulator is the reason the layering earns its keep: the sweep
optimiser, the observation builder and the scorecard can all be tested against
an analytic wake model, with no FLORIS solver, no file I/O and no network.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import pytest

from agentic_wind_farm.domain.models import (
    AtmosphericConditions,
    FarmEvaluation,
    FarmLayout,
    TurbineResult,
    YawSettings,
)

FREESTREAM_POWER_W = 2.0e6
MAX_WAKE_DEFICIT = 0.8

# Narrow enough that the optimum falls inside a +/-30 degree range rather than
# on its edge, so tests can distinguish an interior optimum from a clipped one.
DEFLECTION_SPREAD_DEG = 12.0

# The wake sits slightly off centre, so positive yaw is the productive
# direction. Without this the model would be exactly symmetric in yaw and
# +/-x would tie, making "the best angle" ambiguous and the tests brittle.
WAKE_CENTRE_BIAS_DEG = -2.0


class FakeSimulator:
    """An analytic two-turbine stand-in for FLORIS.

    Turbine 0 loses power to its own yaw as ``cos(yaw)**3``; turbine 1 sits in
    turbine 0's wake, and the deficit falls away as turbine 0 is yawed. The
    resulting trade-off has the same shape as real wake steering, with a known
    interior optimum, but costs microseconds to evaluate.
    """

    def __init__(self) -> None:
        self.calls: list[int] = []

    def evaluate(
        self,
        layout: FarmLayout,
        conditions: AtmosphericConditions,
        yaw_batch: Sequence[YawSettings],
    ) -> list[FarmEvaluation]:
        self.calls.append(len(yaw_batch))
        return [
            FarmEvaluation(
                conditions=conditions,
                yaw=yaw,
                turbines=tuple(
                    TurbineResult(
                        index=index,
                        yaw_angle=yaw.angles[index],
                        power_w=self._power(yaw, index),
                        freestream_power_w=FREESTREAM_POWER_W,
                    )
                    for index in range(layout.n_turbines)
                ),
            )
            for yaw in yaw_batch
        ]

    @staticmethod
    def _power(yaw: YawSettings, index: int) -> float:
        cosine_loss = math.cos(math.radians(yaw.angles[index])) ** 3
        if index == 0:
            return FREESTREAM_POWER_W * cosine_loss

        upstream_yaw = yaw.angles[0]
        offset = (upstream_yaw - WAKE_CENTRE_BIAS_DEG) / DEFLECTION_SPREAD_DEG
        deficit = MAX_WAKE_DEFICIT * math.exp(-(offset**2))
        return FREESTREAM_POWER_W * (1.0 - deficit) * cosine_loss


@pytest.fixture
def simulator() -> FakeSimulator:
    return FakeSimulator()


@pytest.fixture
def layout() -> FarmLayout:
    return FarmLayout(x=(0.0, 500.0), y=(0.0, 0.0))


@pytest.fixture
def conditions() -> AtmosphericConditions:
    return AtmosphericConditions(
        wind_speed=8.0, wind_direction=270.0, turbulence_intensity=0.06
    )


# ---------------------------------------------------------------------------
# Driving the real advisor without a key or a network
# ---------------------------------------------------------------------------
#
# Pydantic AI's FunctionModel stands in for the LLM and returns whatever the test
# dictates, so schema enforcement, output validation and retry behaviour are all
# exercised for real. Shared from here because the web tests need it too: the
# workbench advisor panel now runs the genuine GroqYawAdvisor, and the only thing
# a test replaces is the model behind it.
#
# The pydantic_ai imports are deferred into the fixture bodies so that the domain
# and application suites, which have no use for them, do not pay to load them.


@pytest.fixture
def proposal():
    """Factory for one well-formed answer from the model."""

    def build(angles: list[float], **extra) -> dict:
        payload = {
            "yaw_angles": angles,
            "target_turbines": extra.get("target_turbines", [0]),
            "expected_objective": extra.get("expected_objective", "More power."),
            "rationale": extra.get("rationale", "Deflect the wake."),
        }
        if "expected_gain_percent" in extra:
            payload["expected_gain_percent"] = extra["expected_gain_percent"]
        return payload

    return build


@pytest.fixture
def scripted_model():
    """Factory for a model that returns each proposal in turn on successive attempts."""
    from pydantic_ai.messages import ModelMessage, ModelResponse, ToolCallPart
    from pydantic_ai.models.function import AgentInfo, FunctionModel

    def build(*proposals: dict) -> FunctionModel:
        replies = list(proposals)
        seen: list[list[ModelMessage]] = []
        seen_info: list[AgentInfo] = []

        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            seen.append(messages)
            seen_info.append(info)
            payload = replies.pop(0) if replies else proposals[-1]
            return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, payload)])

        model = FunctionModel(respond)
        model.seen_messages = seen  # type: ignore[attr-defined]
        model.seen_info = seen_info  # type: ignore[attr-defined]
        return model

    return build
