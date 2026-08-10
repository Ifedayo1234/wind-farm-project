"""Assembly of the state description handed to an advisor.

This is the "Inputs" stage of the pipeline set out in the README: wind speed,
wind direction, turbine positions, current yaw angles, individual turbine
power, total farm power and wake interaction information.
"""

from __future__ import annotations

from agentic_wind_farm.domain.constraints import YawConstraints
from agentic_wind_farm.domain.models import (
    FarmEvaluation,
    FarmLayout,
    FarmObservation,
)

WAKE_LOSS_REPORTING_THRESHOLD = 0.01


def build_observation(
    layout: FarmLayout,
    evaluation: FarmEvaluation,
    constraints: YawConstraints | None = None,
) -> FarmObservation:
    """Describe the farm's current operating state.

    The wake interaction information is derived rather than asserted: each
    turbine's loss is measured against its own freestream power, so a turbine
    sitting in a wake shows a large loss while the wake source shows almost
    none.
    """
    constraints = constraints or YawConstraints()

    if len(evaluation.turbines) != layout.n_turbines:
        raise ValueError(
            f"evaluation covers {len(evaluation.turbines)} turbines "
            f"but the layout has {layout.n_turbines}"
        )

    waked = [
        turbine.index
        for turbine in sorted(
            evaluation.turbines,
            key=lambda t: t.wake_loss_fraction,
            reverse=True,
        )
        if turbine.wake_loss_fraction > WAKE_LOSS_REPORTING_THRESHOLD
    ]

    return FarmObservation(
        layout=layout,
        conditions=evaluation.conditions,
        current=evaluation,
        yaw_limits=(constraints.min_deg, constraints.max_deg),
        most_waked_turbines=tuple(waked),
    )


def describe_observation(observation: FarmObservation) -> str:
    """Render an observation as plain text.

    Used both for the CLI report and as the body of the LLM prompt, so that
    what a reader sees on screen is exactly what the model was told.
    """
    conditions = observation.conditions
    lines = [
        "Operating conditions:",
        f"  Wind direction       = {conditions.wind_direction:.1f} deg",
        f"  Wind speed           = {conditions.wind_speed:.1f} m/s",
        f"  Turbulence intensity = {conditions.turbulence_intensity:.3f}",
        "",
        (
            f"Yaw limits: {observation.yaw_limits[0]:.1f} to "
            f"{observation.yaw_limits[1]:.1f} deg"
        ),
        "",
        "Turbines:",
    ]

    for turbine in observation.current.turbines:
        lines.append(
            f"  Turbine {turbine.index}: "
            f"position=({observation.layout.x[turbine.index]:.0f}, "
            f"{observation.layout.y[turbine.index]:.0f}) m, "
            f"yaw={turbine.yaw_angle:.1f} deg, "
            f"power={turbine.power_mw:.3f} MW, "
            f"wake loss={turbine.wake_loss_percent:.1f}%"
        )

    lines += [
        "",
        f"Total farm power = {observation.current.farm_power_mw:.3f} MW",
        (
            f"Farm wake loss   = "
            f"{observation.current.total_wake_loss_fraction * 100:.1f}%"
        ),
    ]

    if observation.most_waked_turbines:
        affected = ", ".join(str(i) for i in observation.most_waked_turbines)
        lines.append(f"Most wake-affected turbines (worst first): {affected}")
    else:
        lines.append("No turbine is materially wake-affected.")

    return "\n".join(lines)
