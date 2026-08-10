"""Operating limits on yaw misalignment.

Replaces the MIN_YAW_ANGLE / MAX_YAW_ANGLE / YAW_STEP constants that were
hard-coded in the original ``phd_wake_control.main`` script, so that the search
range becomes an explicit, testable input rather than a module-level literal.
"""

from __future__ import annotations

import math
from typing import Annotated, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator


class YawConstraints(BaseModel):
    """The admissible yaw angles for a turbine.

    The defaults mirror the +/-30 degree range used by the original scripts,
    which reflects the structural limit typically imposed on real machines.
    """

    model_config = ConfigDict(frozen=True)

    min_deg: Annotated[float, Field(ge=-90.0, le=90.0)] = -30.0
    max_deg: Annotated[float, Field(ge=-90.0, le=90.0)] = 30.0
    step_deg: Annotated[float, Field(gt=0.0)] = 1.0

    @model_validator(mode="after")
    def _range_must_be_ordered(self) -> Self:
        if self.min_deg >= self.max_deg:
            raise ValueError(
                f"min_deg must be below max_deg, got {self.min_deg} and {self.max_deg}"
            )
        return self

    def candidates(self) -> tuple[float, ...]:
        """Every admissible angle, inclusive of both bounds.

        The final step is snapped to ``max_deg`` so that the upper bound is
        always evaluated even when the range is not an exact multiple of the
        step size.
        """
        count = math.floor((self.max_deg - self.min_deg) / self.step_deg) + 1
        angles = [self.min_deg + i * self.step_deg for i in range(count)]
        if angles[-1] < self.max_deg:
            angles.append(self.max_deg)
        return tuple(round(angle, 6) for angle in angles)

    def clamp(self, angle: float) -> float:
        """Pull an angle inside the admissible range.

        Used on advisor output: an LLM may well propose an angle beyond the
        structural limit, and the limit is not negotiable.
        """
        return min(max(angle, self.min_deg), self.max_deg)

    def is_at_bound(self, angle: float, tolerance: float = 1e-9) -> bool:
        """True when an angle sits on either edge of the range.

        A search result on a bound means the true optimum may lie outside the
        range and has simply been clipped, so it is reported rather than
        silently presented as optimal.
        """
        return (
            abs(angle - self.min_deg) <= tolerance
            or abs(angle - self.max_deg) <= tolerance
        )
