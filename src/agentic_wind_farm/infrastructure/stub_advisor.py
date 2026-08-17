"""A stand-in for the LLM advisor, where a real call cannot be afforded.

:class:`~agentic_wind_farm.infrastructure.groq_advisor.GroqYawAdvisor` needs an
API key, a network, and several seconds per call. The workbench pays that price and
asks the live model. The **sweep** page cannot: it re-runs every advisor at every
condition, so one sweep would be dozens of sequential round trips. That is where
this advisor still stands in, and the series it produces is labelled *simulated*
wherever it is drawn.

It is also what made the panel designable in the first place -- six states to get
right, three of which only appear when something goes wrong, which are precisely
the ones a live model will not produce on demand. :class:`ForcedOutcome` still
selects them for anything that needs to reach those states deliberately.

So this advisor fakes the *output* while keeping the interface honest:

* It produces a plausibly imperfect answer rather than a good one. Serial refine
  gives the near-optimal setting, then the angles are pulled back to 83 per cent
  and rounded to multiples of five degrees -- a real model proposes round numbers
  and lands short. If the stub returned the optimum, the scorecard would always
  read 100 per cent and the panel that exists to show a shortfall would never show
  one.
* It claims more than it achieved, filling in ``expected_gain_percent`` the way the
  real model does. The design puts the model's own estimate beside the measured
  figure specifically to mark the difference, so the stub has to produce a claim
  worth distrusting.
* Its failures are selectable rather than random, via :class:`ForcedOutcome`.

What it does *not* fake is latency: ``recommend`` is synchronous and
port-conforming, exactly like the real advisor. Timing belongs to the caller, which
in the app is a background event handler.
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from enum import StrEnum

from agentic_wind_farm.application.serial_refine import SerialRefineOptimiser
from agentic_wind_farm.domain.constraints import YawConstraints
from agentic_wind_farm.domain.models import (
    FarmObservation,
    YawRecommendation,
    YawSettings,
)
from agentic_wind_farm.domain.ports import WakeSimulator
from agentic_wind_farm.infrastructure.groq_advisor import GroqAdvisorError

STUB_MODEL_NAME = "openai/gpt-oss-120b (simulated)"

_SHORTFALL = 0.83
"""How much of the achievable angle the stub proposes.

Chosen so the scorecard lands in a believable band rather than at either extreme:
close enough to look like advice, short enough that the gap is the story.
"""

_ROUNDING_DEG = 5.0
"""Models propose round numbers. Held as a constant because the rationale text
below cites it, and the two must not drift apart."""


class ForcedOutcome(StrEnum):
    """Which of the advisor's outcomes to produce.

    The design calls this "prototype scaffolding", and it is what makes the five
    advisor panels developable: without it, "advisor correcting" appears about a
    quarter of the time and "advisor failed" essentially never.
    """

    NORMAL = "normal"
    CORRECTING = "correcting"
    """The model proposed an inadmissible angle and is asked to revise.

    The real advisor reaches this through pydantic-ai's ``ModelRetry``, which
    roughly doubles the round trip. Worth showing rather than hiding: a retry is
    the guard that stops an out-of-range angle reaching the farm.
    """

    UNAVAILABLE = "unavailable"
    FAILED = "failed"


class StubYawAdvisor:
    """A :class:`~agentic_wind_farm.domain.ports.YawAdvisor` that invents nothing.

    Every number it reports is simulated by the wake model; only the reasoning is
    canned. That keeps the distinction the design insists on -- what the model
    claims versus what the wake model measures -- meaningful even in the stub.
    """

    def __init__(
        self,
        simulator: WakeSimulator,
        constraints: YawConstraints | None = None,
        adjustable: Sequence[int] | None = None,
        outcome: ForcedOutcome = ForcedOutcome.NORMAL,
        seed: int | None = None,
    ) -> None:
        self._simulator = simulator
        self._constraints = constraints or YawConstraints()
        self._adjustable = None if adjustable is None else tuple(adjustable)
        self._outcome = outcome
        self._random = random.Random(seed)

    @property
    def model_name(self) -> str:
        return STUB_MODEL_NAME

    def recommend(self, observation: FarmObservation) -> YawRecommendation:
        """Propose a setting, or fail the way the real advisor fails.

        Raises:
            GroqAdvisorError: when the forced outcome is ``FAILED``. The real
                exception type, so the panel's error path is the same one that
                will handle a real failure.
        """
        if self._outcome is ForcedOutcome.FAILED:
            raise GroqAdvisorError(
                "the model could not produce a valid recommendation within its retries"
            )

        layout = observation.layout
        adjustable = (
            tuple(range(layout.n_turbines))
            if self._adjustable is None
            else self._adjustable
        )

        # Start from a near-optimal answer, then degrade it the way a model would.
        refined = SerialRefineOptimiser(
            self._simulator, self._constraints, adjustable=adjustable
        ).optimise(layout, observation.conditions, observation.current.yaw.angles)

        angles = list(observation.current.yaw.angles)
        for index in adjustable:
            proposed = refined.angles[index] * _SHORTFALL
            rounded = round(proposed / _ROUNDING_DEG) * _ROUNDING_DEG
            angles[index] = self._constraints.clamp(rounded)

        return YawRecommendation(
            yaw=YawSettings(angles=tuple(angles)),
            target_turbines=tuple(i for i in adjustable if angles[i] != 0.0),
            expected_objective=(
                "Deflect the wake of the leading machines clear of the rotors "
                "behind them, accepting an upstream loss to raise total farm output."
            ),
            rationale=self._rationale(observation, adjustable, angles),
            source="llm",
            # Claimed against the gain this setting actually produces, which the
            # stub can measure because it has the simulator the real advisor does
            # not. Overstated on purpose: see below.
            expected_gain_percent=self.overstated_claim_percent(
                self._measured_gain_percent(observation, angles)
            ),
        )

    def _measured_gain_percent(
        self, observation: FarmObservation, angles: Sequence[float]
    ) -> float:
        """What the proposal is worth, so the claim has something to overstate."""
        baseline_w = observation.current.farm_power_w
        if baseline_w <= 0.0:
            return 0.0
        proposed = self._simulator.evaluate(
            observation.layout,
            observation.conditions,
            [YawSettings(angles=tuple(angles))],
        )[0]
        return (proposed.farm_power_w - baseline_w) / baseline_w * 100.0

    def overstated_claim_percent(self, measured_gain_percent: float) -> float:
        """What the model says it achieved: more than it did.

        The design shows this next to the measured gain and labels it "not
        measured", because an advisor's confidence in its own answer is not
        evidence about the answer.
        """
        return abs(measured_gain_percent) * (1.5 + self._random.random())

    def will_correct(self) -> bool:
        """Whether this call should show the correcting stage."""
        if self._outcome is ForcedOutcome.CORRECTING:
            return True
        return self._outcome is ForcedOutcome.NORMAL and self._random.random() < 0.25

    def _rationale(
        self,
        observation: FarmObservation,
        adjustable: Sequence[int],
        angles: Sequence[float],
    ) -> str:
        upstream = observation.upstream_turbine
        moved = [index for index in adjustable if angles[index] != 0.0]
        if not moved:
            return (
                "No machine sits far enough downstream of another to be worth "
                "steering at this wind direction, so every rotor is left aligned. "
                "Yawing here would cost power without recovering any."
            )

        first = moved[0]
        return (
            f"T{upstream} sits upstream at this direction and carries most of the "
            f"wake, so it is the angle worth spending. Yawing T{first} to "
            f"{angles[first]:+.0f} degrees pushes the deficit off the rotors behind "
            f"it: the upstream machine gives up power and the farm still gains. "
            f"Angles are held at multiples of {_ROUNDING_DEG:.0f} degrees because "
            f"finer settings are within the noise of the yaw controller."
        )
