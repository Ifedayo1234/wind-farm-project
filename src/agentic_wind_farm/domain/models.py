"""Domain models describing a wind farm, its operating point and its results.

Every model here is frozen and free of I/O. Nothing in this module imports
FLORIS, the Groq client or the environment, which is what allows the rest of
the package to be exercised without a solver or a network connection.
"""

from __future__ import annotations

from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

Degrees = Annotated[float, Field(ge=-90.0, le=90.0)]


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True)


class FarmLayout(_Frozen):
    """Turbine positions in metres, in a west-to-east coordinate system."""

    x: tuple[float, ...]
    y: tuple[float, ...]
    turbine_type: str = "nrel_5MW"

    @model_validator(mode="after")
    def _coordinates_must_pair_up(self) -> Self:
        if len(self.x) != len(self.y):
            raise ValueError(
                f"layout x and y must have the same length, "
                f"got {len(self.x)} and {len(self.y)}"
            )
        if not self.x:
            raise ValueError("layout must contain at least one turbine")
        return self

    @property
    def n_turbines(self) -> int:
        return len(self.x)


class AtmosphericConditions(_Frozen):
    """A single operating point.

    Wind direction follows the meteorological convention used by FLORIS: the
    direction the wind blows *from*, so 270 degrees is a westerly.
    """

    wind_speed: Annotated[float, Field(gt=0.0, le=100.0)]
    wind_direction: Annotated[float, Field(ge=0.0, lt=360.0)] = 270.0
    turbulence_intensity: Annotated[float, Field(gt=0.0, le=1.0)] = 0.06


class YawSettings(_Frozen):
    """Yaw misalignment per turbine, in degrees, positive counter-clockwise."""

    angles: tuple[Degrees, ...]

    @classmethod
    def zeros(cls, n_turbines: int) -> YawSettings:
        return cls(angles=(0.0,) * n_turbines)

    @classmethod
    def single(cls, n_turbines: int, index: int, angle: float) -> YawSettings:
        """Yaw one turbine and leave the rest aligned."""
        if not 0 <= index < n_turbines:
            raise IndexError(f"turbine {index} outside farm of {n_turbines}")
        angles = [0.0] * n_turbines
        angles[index] = angle
        return cls(angles=tuple(angles))

    def matches(self, layout: FarmLayout) -> bool:
        return len(self.angles) == layout.n_turbines

    @property
    def is_aligned(self) -> bool:
        """True when every turbine faces the wind squarely."""
        return all(angle == 0.0 for angle in self.angles)


class TurbineResult(_Frozen):
    """Per-turbine outcome of a single simulation."""

    index: int
    yaw_angle: float
    power_w: Annotated[float, Field(ge=0.0)]
    freestream_power_w: Annotated[float, Field(ge=0.0)]

    @property
    def power_mw(self) -> float:
        return self.power_w / 1e6

    @property
    def wake_loss_fraction(self) -> float:
        """Share of freestream power lost to upstream wakes and to yaw.

        Zero when the turbine performs as if standing in undisturbed flow.
        """
        if self.freestream_power_w <= 0.0:
            return 0.0
        return 1.0 - (self.power_w / self.freestream_power_w)

    @property
    def wake_loss_percent(self) -> float:
        return self.wake_loss_fraction * 100.0


class FarmEvaluation(_Frozen):
    """The result of simulating one yaw configuration at one operating point."""

    conditions: AtmosphericConditions
    yaw: YawSettings
    turbines: tuple[TurbineResult, ...]

    @property
    def farm_power_w(self) -> float:
        return sum(turbine.power_w for turbine in self.turbines)

    @property
    def farm_power_mw(self) -> float:
        return self.farm_power_w / 1e6

    @property
    def freestream_power_w(self) -> float:
        return sum(turbine.freestream_power_w for turbine in self.turbines)

    @property
    def total_wake_loss_fraction(self) -> float:
        freestream = self.freestream_power_w
        if freestream <= 0.0:
            return 0.0
        return 1.0 - (self.farm_power_w / freestream)


class FarmObservation(_Frozen):
    """Everything an advisor is told about the farm's current state.

    This is the "Inputs" stage of the pipeline described in the README, and it
    is deliberately the *only* thing passed to an advisor. Keeping it a plain
    serialisable model means the same observation can be sent to the LLM,
    logged for a thesis appendix, or replayed in a test.
    """

    layout: FarmLayout
    conditions: AtmosphericConditions
    current: FarmEvaluation
    yaw_limits: tuple[float, float]
    most_waked_turbines: tuple[int, ...]

    @property
    def upstream_turbine(self) -> int:
        """Index of the least wake-affected turbine, i.e. the wake source."""
        return min(
            range(len(self.current.turbines)),
            key=lambda i: self.current.turbines[i].wake_loss_fraction,
        )


class YawRecommendation(_Frozen):
    """An advisor's proposal, plus its stated reasoning.

    `source` records which advisor produced it so that sweep results and LLM
    results remain distinguishable once they are logged side by side.

    `expected_gain_percent` is the advisor's *own* estimate of what it achieved.
    It is held apart from every measured figure in this module deliberately: it
    is an assertion, not evidence, and the only honest thing to do with it is
    show it beside the wake model's measurement and say which is which. An
    advisor that offers no estimate leaves it `None` rather than claiming zero.
    """

    yaw: YawSettings
    target_turbines: tuple[int, ...] = ()
    expected_objective: str = ""
    rationale: str = ""
    source: Literal["sweep", "llm", "baseline"] = "sweep"
    expected_gain_percent: float | None = None


class OptimisationOutcome(_Frozen):
    """A recommendation measured against the aligned-rotor baseline."""

    baseline: FarmEvaluation
    recommended: FarmEvaluation
    recommendation: YawRecommendation
    optimum_at_bound: bool = False

    @property
    def gain_w(self) -> float:
        return self.recommended.farm_power_w - self.baseline.farm_power_w

    @property
    def gain_mw(self) -> float:
        return self.gain_w / 1e6

    @property
    def gain_percent(self) -> float:
        if self.baseline.farm_power_w <= 0.0:
            return 0.0
        return (self.gain_w / self.baseline.farm_power_w) * 100.0
