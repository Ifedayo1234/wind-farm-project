"""The interfaces the outer layers must satisfy.

These protocols are the seam of the architecture. The application layer is
written against them, so a FLORIS solver or a Groq model can be swapped for a
fake in a test without any production code changing.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol, runtime_checkable

from agentic_wind_farm.domain.models import (
    AtmosphericConditions,
    FarmEvaluation,
    FarmLayout,
    FarmObservation,
    YawRecommendation,
    YawSettings,
)


@runtime_checkable
class WakeSimulator(Protocol):
    """Evaluates yaw configurations against a wake model.

    The API is deliberately batch-first. FLORIS vectorises across operating
    conditions, so evaluating a whole sweep in one call is dramatically faster
    than looping: the 61-angle sweep measures 35x quicker as a single batch,
    with bit-identical results. A one-configuration-per-call interface would
    force every caller back into that slow loop.
    """

    def evaluate(
        self,
        layout: FarmLayout,
        conditions: AtmosphericConditions,
        yaw_batch: Sequence[YawSettings],
    ) -> list[FarmEvaluation]:
        """Simulate each yaw setting, returning results in the input order."""
        ...


@runtime_checkable
class YawAdvisor(Protocol):
    """Proposes a yaw configuration for the observed farm state.

    Implemented both by the exhaustive sweep, which defines ground truth, and
    by the LLM. Sharing one interface is what makes the two directly
    comparable.
    """

    def recommend(self, observation: FarmObservation) -> YawRecommendation:
        """Return a proposed yaw configuration for the given observation."""
        ...
