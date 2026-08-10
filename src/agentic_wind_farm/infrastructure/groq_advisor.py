"""Groq-backed implementation of the :class:`YawAdvisor` port.

Built on a Pydantic AI :class:`~pydantic_ai.Agent` whose ``output_type`` is a
pydantic model. The schema is derived from that model and enforced by the
framework, so the JSON contract lives in one typed place rather than in prose
inside the prompt.

An output validator checks what the schema cannot: that the number of angles
matches the farm, and that every angle respects the structural yaw limit. A
failure there raises :class:`~pydantic_ai.ModelRetry`, which hands the model a
specific correction and asks again.

The result is still only a *recommendation*: it is simulated by the wake model
before any gain is reported, so an advisor cannot misreport a result.
"""

from __future__ import annotations

from dataclasses import dataclass

from pydantic import BaseModel, Field
from pydantic_ai import Agent, ModelRetry, RunContext, UnexpectedModelBehavior
from pydantic_ai.exceptions import ModelAPIError
from pydantic_ai.models import Model
from pydantic_ai.models.groq import GroqModel
from pydantic_ai.providers.groq import GroqProvider
from pydantic_ai.settings import ModelSettings

from agentic_wind_farm.application.observation import describe_observation
from agentic_wind_farm.domain.constraints import YawConstraints
from agentic_wind_farm.domain.models import (
    FarmObservation,
    YawRecommendation,
    YawSettings,
)
from agentic_wind_farm.infrastructure.config import Settings, get_settings

INSTRUCTIONS = """\
You are a wind farm control engineer advising on wake steering.

Yawing an upstream turbine away from the wind deflects its wake sideways. The \
yawed turbine loses some of its own power, but a downstream turbine that was \
sitting in that wake recovers more, so total farm power can rise.

You will be given the current state of a wind farm. Recommend a yaw angle for \
every turbine, in degrees, positive counter-clockwise, with the goal of \
maximising total farm power.

Guidance:
- A turbine with no machine downstream of it gains nothing from being yawed; \
misaligning it only costs power.
- Turbines reporting a high wake loss are the ones being harmed. The fix is \
usually to yaw whichever turbine is upstream of them.
- Never propose an angle outside the stated yaw limits. They are a structural \
limit on the machine, not a preference.
- Return exactly one angle per turbine, in turbine index order."""


class YawProposal(BaseModel):
    """The agent's output type.

    Pydantic AI derives the model-facing schema from this class, so the field
    descriptions below are what the model is actually told about each field.
    """

    yaw_angles: list[float] = Field(
        description=(
            "One yaw angle per turbine, in turbine index order, in degrees, "
            "positive counter-clockwise. Must contain exactly as many entries "
            "as the farm has turbines."
        )
    )
    target_turbines: list[int] = Field(
        default_factory=list,
        description="Indices of the turbines actually being adjusted.",
    )
    expected_objective: str = Field(
        default="",
        description="One sentence on what the change is meant to achieve.",
    )
    rationale: str = Field(
        default="",
        description="Two or three sentences justifying the recommendation.",
    )


@dataclass(frozen=True)
class AdvisorContext:
    """Run-scoped facts the output validator needs.

    Passed as agent dependencies because the admissible answer depends on the
    farm being observed, which is not known when the agent is constructed.
    """

    n_turbines: int
    constraints: YawConstraints


class GroqAdvisorError(RuntimeError):
    """Raised when the model cannot be induced to return a usable answer."""


def _validate_proposal(
    ctx: RunContext[AdvisorContext],
    proposal: YawProposal,
) -> YawProposal:
    """Reject answers the JSON schema cannot rule out.

    Raising ``ModelRetry`` sends the reason back to the model and asks for
    another attempt, rather than quietly repairing the answer. That matters
    here: silently clamping an 85 degree proposal to the 30 degree limit would
    turn an inadmissible recommendation into the optimal one and flatter the
    advisor's score.
    """
    expected = ctx.deps.n_turbines
    if len(proposal.yaw_angles) != expected:
        raise ModelRetry(
            f"You returned {len(proposal.yaw_angles)} yaw angles but the farm "
            f"has {expected} turbines. Return exactly one angle per turbine, "
            f"in turbine index order."
        )

    limits = ctx.deps.constraints
    out_of_range = [
        angle
        for angle in proposal.yaw_angles
        if angle < limits.min_deg or angle > limits.max_deg
    ]
    if out_of_range:
        raise ModelRetry(
            f"These angles are outside the permitted yaw range "
            f"{limits.min_deg:.1f} to {limits.max_deg:.1f} degrees: "
            f"{out_of_range}. Revise them to lie within the range."
        )

    return proposal


def _to_recommendation(
    proposal: YawProposal,
    observation: FarmObservation,
) -> YawRecommendation:
    """Translate the agent's output into the domain type.

    The angles need no clamping here: the output validator has already
    established that every one of them lies within the yaw limits.
    """
    n_turbines = observation.layout.n_turbines
    targets = tuple(
        index for index in proposal.target_turbines if 0 <= index < n_turbines
    )

    return YawRecommendation(
        yaw=YawSettings(angles=tuple(proposal.yaw_angles)),
        target_turbines=targets,
        expected_objective=proposal.expected_objective,
        rationale=proposal.rationale,
        source="llm",
    )


class GroqYawAdvisor:
    """Asks a Groq-hosted model to propose a yaw configuration."""

    def __init__(
        self,
        model: Model | str | None = None,
        settings: Settings | None = None,
        constraints: YawConstraints | None = None,
    ) -> None:
        """
        Args:
            model: the Pydantic AI model to run. Defaults to the Groq model
                named in the settings. Tests pass a ``FunctionModel`` or
                ``TestModel`` here, so no API key or network is needed.
            settings: credentials and model parameters.
            constraints: the yaw limits the proposal must respect.
        """
        self._settings = settings or get_settings()
        self._constraints = constraints or YawConstraints()
        self._agent = Agent[AdvisorContext, YawProposal](
            model if model is not None else self._build_model(),
            output_type=YawProposal,
            deps_type=AdvisorContext,
            instructions=INSTRUCTIONS,
            model_settings=ModelSettings(
                temperature=self._settings.groq_temperature,
                timeout=self._settings.groq_timeout_s,
            ),
            retries=self._settings.groq_max_retries + 1,
        )
        self._agent.output_validator(_validate_proposal)

    @property
    def agent(self) -> Agent[AdvisorContext, YawProposal]:
        """The underlying agent, exposed so tests can override its model."""
        return self._agent

    def _build_model(self) -> Model:
        return GroqModel(
            self._settings.groq_model,
            provider=GroqProvider(
                api_key=self._settings.require_groq_api_key()
            ),
        )

    def recommend(self, observation: FarmObservation) -> YawRecommendation:
        """Ask the model for a yaw configuration and validate what comes back."""
        context = AdvisorContext(
            n_turbines=observation.layout.n_turbines,
            constraints=self._constraints,
        )

        try:
            result = self._agent.run_sync(
                self.build_prompt(observation), deps=context
            )
        except UnexpectedModelBehavior as error:
            raise GroqAdvisorError(
                f"Groq did not return a valid recommendation within "
                f"{self._settings.groq_max_retries + 1} attempt(s): {error}"
            ) from error
        except ModelAPIError as error:
            raise GroqAdvisorError(f"Groq API call failed: {error}") from error

        return _to_recommendation(result.output, observation)

    @staticmethod
    def build_prompt(observation: FarmObservation) -> str:
        """The user message: the observation, rendered exactly as reported."""
        return (
            f"{describe_observation(observation)}\n\n"
            f"Recommend a yaw angle for each of the "
            f"{observation.layout.n_turbines} turbines."
        )
