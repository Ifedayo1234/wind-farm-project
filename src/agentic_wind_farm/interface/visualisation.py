"""Wake field plotting.

Ported from the plotting block of ``phd_wake_control.main``, with the figure
returned rather than shown, and the axes accepted as an argument, so the same
function serves the CLI, a notebook and a saved thesis figure.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from floris.flow_visualization import visualize_cut_plane
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from agentic_wind_farm.domain.models import (
    FarmLayout,
    OptimisationOutcome,
    YawSettings,
)
from agentic_wind_farm.infrastructure.floris_simulator import FlorisWakeSimulator

# NREL 5MW geometry, matching the turbine type in the FLORIS configuration.
ROTOR_RADIUS_M = 63.0
HUB_HEIGHT_M = 90.0


def plot_wake_field(
    simulator: FlorisWakeSimulator,
    layout: FarmLayout,
    outcome: OptimisationOutcome,
    ax: Axes | None = None,
    hub_height: float = HUB_HEIGHT_M,
    rotor_radius: float = ROTOR_RADIUS_M,
) -> Figure:
    """Draw the horizontal flow field for a recommended yaw configuration.

    Rotors are drawn at their true orientation, so a yawed machine is visibly
    turned relative to an aligned one.
    """
    yaw = outcome.recommendation.yaw
    conditions = outcome.baseline.conditions
    x_bounds, y_bounds = _plot_bounds(layout, rotor_radius)

    plane = simulator.horizontal_plane(
        layout=layout,
        conditions=conditions,
        yaw=yaw,
        height=hub_height,
        x_bounds=x_bounds,
        y_bounds=y_bounds,
    )

    if ax is None:
        figure, ax = plt.subplots(figsize=(12, 5))
    else:
        # A SubFigure has neither tight_layout nor savefig, so an axes drawn
        # from one cannot honour this function's contract. Say so plainly
        # rather than failing later inside Matplotlib.
        parent = ax.get_figure()
        if not isinstance(parent, Figure):
            raise ValueError(
                "ax must belong to a top-level Figure, not a "
                f"{type(parent).__name__}"
            )
        figure = parent

    visualize_cut_plane(plane, ax=ax)
    ax.set_xlim(x_bounds)
    ax.set_ylim(y_bounds)

    _draw_rotors(ax, layout, yaw, rotor_radius)
    _label_turbines(ax, layout, outcome, rotor_radius)
    _annotate_conditions(ax, outcome)

    ax.set_title(
        f"Total farm power = {outcome.recommended.farm_power_mw:.2f} MW "
        f"({outcome.gain_percent:+.2f}% vs aligned baseline)",
        fontsize=14,
        fontweight="bold",
    )
    ax.set_xlabel("Downwind distance (m)", fontsize=12)
    ax.set_ylabel("Crosswind distance (m)", fontsize=12)

    figure.tight_layout()
    return figure


def _plot_bounds(
    layout: FarmLayout,
    rotor_radius: float,
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Frame the farm with room downwind for the wake to develop."""
    margin = 4 * rotor_radius
    wake_length = 10 * rotor_radius
    return (
        (min(layout.x) - margin, max(layout.x) + wake_length),
        (min(layout.y) - margin, max(layout.y) + margin),
    )


def _draw_rotors(
    ax: Axes,
    layout: FarmLayout,
    yaw: YawSettings,
    rotor_radius: float,
) -> None:
    for index, (x, y) in enumerate(zip(layout.x, layout.y, strict=True)):
        # An aligned rotor is drawn vertically on the x-y plane; the yaw angle
        # rotates it from there.
        angle = np.radians(90.0 + yaw.angles[index])
        dx = rotor_radius * np.cos(angle)
        dy = rotor_radius * np.sin(angle)
        ax.plot(
            [x - dx, x + dx],
            [y - dy, y + dy],
            color="black",
            linewidth=4,
            zorder=10,
        )


def _label_turbines(
    ax: Axes,
    layout: FarmLayout,
    outcome: OptimisationOutcome,
    rotor_radius: float,
) -> None:
    for turbine in outcome.recommended.turbines:
        ax.text(
            layout.x[turbine.index],
            layout.y[turbine.index] + rotor_radius + 25,
            (
                f"Turbine {turbine.index}\n"
                f"Yaw = {turbine.yaw_angle:.1f}°\n"
                f"{turbine.power_mw:.2f} MW"
            ),
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
            zorder=11,
        )


def _annotate_conditions(ax: Axes, outcome: OptimisationOutcome) -> None:
    conditions = outcome.baseline.conditions
    label = (
        f"Wind direction = {conditions.wind_direction:.0f}°\n"
        f"Wind speed = {conditions.wind_speed:.1f} m/s\n"
        f"Turbulence intensity = {conditions.turbulence_intensity:.3f}\n"
        f"Advisor = {outcome.recommendation.source}"
    )
    ax.text(
        0.04,
        0.08,
        label,
        transform=ax.transAxes,
        fontsize=9,
        color="white",
        va="bottom",
        bbox={
            "facecolor": "black",
            "alpha": 0.75,
            "edgecolor": "none",
            "boxstyle": "round",
        },
        zorder=12,
    )
