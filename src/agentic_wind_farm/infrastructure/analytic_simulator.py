"""A fast analytic wake model, standing in for FLORIS during UI development.

FLORIS is the reference solver, but it costs on the order of a second per
evaluation batch. That is fine for the CLI and impossible for a user interface
that redraws a 61-point curve behind a slider, so this module provides a
closed-form Gaussian wake model instead: a single-wake velocity deficit with
yaw deflection, combined by sum-of-squares superposition, and a cubic power
curve.

It is not a placeholder returning invented numbers. The coefficients are
calibrated so that the two-turbine validation case pinned in
``tests/test_floris_integration.py`` comes out right -- 1.754 MW and 0.355 MW at
8 m/s from the west, a farm total of 2.109 MW, and a +30 degree optimum worth
+3.37 per cent. Away from that operating point it is an approximation, and the
docstrings say where.

It satisfies :class:`~agentic_wind_farm.domain.ports.WakeSimulator`, so swapping
:class:`~agentic_wind_farm.infrastructure.floris_simulator.FlorisWakeSimulator`
back in is a constructor argument.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from agentic_wind_farm.domain.models import (
    AtmosphericConditions,
    FarmEvaluation,
    FarmLayout,
    TurbineResult,
    YawSettings,
)

# NREL 5 MW reference turbine, matching config/gch.yaml.
ROTOR_DIAMETER_M = 126.0
ROTOR_RADIUS_M = ROTOR_DIAMETER_M / 2.0
HUB_HEIGHT_M = 90.0
RATED_POWER_MW = 5.0
CUT_IN_MS = 3.0
CUT_OUT_MS = 25.0

_AIR_DENSITY = 1.225
_ROTOR_AREA = math.pi * ROTOR_RADIUS_M**2
# Power coefficient chosen so that power(8 m/s) is 1.754 MW, the figure FLORIS
# reports for an unwaked NREL 5 MW rotor in the validation case.
_POWER_COEFFICIENT = 0.44866
_THRUST_COEFFICIENT = 0.79
# Exponent on cos(yaw) in the power loss of a misaligned rotor.
_YAW_POWER_EXPONENT = 1.872
# Initial wake width at the rotor, in rotor diameters.
_NEAR_WAKE_WIDTH = 0.28184
# Wakes only exist downstream; inside this distance the model says nothing.
_MIN_DOWNSTREAM_D = 0.2
# A rotor never loses all of its inflow, and the Gaussian tail must not be
# allowed to imply it.
_MAX_DEFICIT = 0.95

_POWER_SCALE_MW = 0.5 * _AIR_DENSITY * _ROTOR_AREA * _POWER_COEFFICIENT / 1e6


@dataclass(frozen=True, slots=True)
class DetailedTurbine:
    """One turbine's outcome, including quantities the domain model omits."""

    index: int
    yaw_angle: float
    power_w: float
    freestream_power_w: float
    unyawed_power_w: float
    """Power at this rotor's waked inflow with the rotor aligned.

    The difference between this and ``power_w`` is the cost of yawing, which is
    what lets the interface report a wake loss that excludes the yaw penalty.
    """

    velocity_deficit: float
    """Fraction of freestream wind speed lost to upstream wakes, 0 to 0.95."""

    @property
    def wake_loss_fraction(self) -> float:
        """Loss from upstream wakes alone, excluding the yaw penalty."""
        if self.freestream_power_w <= 0.0:
            return 0.0
        return 1.0 - (self.unyawed_power_w / self.freestream_power_w)


@dataclass(frozen=True, slots=True)
class DetailedEvaluation:
    """A single evaluation, with the extra per-turbine detail the UI wants.

    FLORIS cannot cheaply supply ``unyawed_power_w`` -- getting it would mean a
    second solve -- so callers that must work against either simulator should
    fall back to :attr:`TurbineResult.wake_loss_fraction`, which folds the yaw
    penalty into the loss.
    """

    conditions: AtmosphericConditions
    yaw: YawSettings
    turbines: tuple[DetailedTurbine, ...]

    @property
    def farm_power_w(self) -> float:
        return sum(turbine.power_w for turbine in self.turbines)

    @property
    def freestream_power_w(self) -> float:
        return sum(turbine.freestream_power_w for turbine in self.turbines)

    def to_farm_evaluation(self) -> FarmEvaluation:
        """Narrow to the domain model, for the application layer.

        A conversion rather than a second solve: everything the domain model
        needs is already here. Callers that want both the domain view and the
        extra detail should evaluate once and convert.
        """
        return FarmEvaluation(
            conditions=self.conditions,
            yaw=self.yaw,
            turbines=tuple(
                TurbineResult(
                    index=turbine.index,
                    yaw_angle=turbine.yaw_angle,
                    power_w=turbine.power_w,
                    freestream_power_w=turbine.freestream_power_w,
                )
                for turbine in self.turbines
            ),
        )


def flow_unit_vectors(wind_direction_deg: float) -> tuple[float, float, float, float]:
    """Return ``(dx, dy, nx, ny)``: the downwind and crosswind unit vectors.

    Follows the meteorological convention used throughout the domain: the
    direction is where the wind blows *from*, so 270 degrees is a westerly and
    the flow travels towards positive x.
    """
    theta = math.radians(wind_direction_deg)
    downwind = (-math.sin(theta), -math.cos(theta))
    crosswind = (-downwind[1], downwind[0])
    return (*downwind, *crosswind)


def power_mw(wind_speed: NDArray[np.float64] | float) -> NDArray[np.float64]:
    """Power produced by an aligned rotor in undisturbed flow, in megawatts.

    A cubic law capped at rated power, and zero outside the operating window.
    """
    speed = np.asarray(wind_speed, dtype=np.float64)
    cubic = _POWER_SCALE_MW * speed**3
    within_limits = (speed >= CUT_IN_MS) & (speed <= CUT_OUT_MS)
    return np.where(within_limits, np.minimum(RATED_POWER_MW, cubic), 0.0)


def wake_expansion_rate(turbulence_intensity: float) -> float:
    """How fast the wake widens with distance, as a function of turbulence."""
    return 0.004 + 0.38 * turbulence_intensity


def single_wake_deficit(
    downstream_m: NDArray[np.float64],
    crosswind_m: NDArray[np.float64],
    source_yaw_deg: NDArray[np.float64],
    turbulence_intensity: float,
) -> NDArray[np.float64]:
    """Velocity deficit from one yawed rotor, at points in its own frame.

    ``downstream_m`` and ``crosswind_m`` are measured from the wake source, with
    ``downstream_m`` positive in the flow direction. A yawed rotor deflects its
    wake sideways, which is the entire mechanism wake steering exploits.

    Returns a fraction of freestream wind speed, capped at 0.95.
    """
    down = np.asarray(downstream_m, dtype=np.float64)
    cross = np.asarray(crosswind_m, dtype=np.float64)
    yaw = np.asarray(source_yaw_deg, dtype=np.float64)

    gamma = np.radians(yaw)
    cos_gamma = np.cos(gamma)

    width = wake_expansion_rate(turbulence_intensity) * (
        down / ROTOR_DIAMETER_M
    ) + _NEAR_WAKE_WIDTH
    # Peak deficit on the wake centreline. The thrust a yawed rotor applies
    # along the flow falls with cos(yaw)^2, which is why steering costs the
    # upstream machine power.
    area_term = 8.0 * width**2
    thrust = _THRUST_COEFFICIENT * cos_gamma**2
    saturated = area_term <= thrust
    # Evaluate the unsaturated branch on a safe operand so the sqrt never sees a
    # negative number, then discard it where the wake has saturated.
    ratio = np.where(saturated, 0.0, thrust / np.where(saturated, 1.0, area_term))
    peak = np.where(saturated, _MAX_DEFICIT, np.minimum(_MAX_DEFICIT, 1.0 - np.sqrt(1.0 - ratio)))

    # Deflection angle of the wake centreline, and an empirical correction that
    # keeps the deflected centreline in step with the reference solver.
    #
    # The leading sign matters and is easy to get wrong: positive yaw pushes the
    # wake towards *negative* crosswind. The design prototype had it the other
    # way round, which is invisible in the two-turbine reference case -- with the
    # downstream rotor dead in line, the deficit is even in yaw and plus or minus
    # thirty degrees tie exactly. It is not invisible for any layout that is not
    # collinear, where it would recommend steering into the wake it is trying to
    # avoid. Pinned against FLORIS in
    # tests/infrastructure/test_analytic_floris_cross_check.py.
    safe_cos = np.where(np.abs(cos_gamma) < 1e-9, 1e-9, cos_gamma)
    skew = -0.3 * (gamma / safe_cos) * (
        1.0 - np.sqrt(np.maximum(0.0, 1.0 - _THRUST_COEFFICIENT * cos_gamma))
    )
    correction = np.clip(1.0985 - 0.0061 * np.abs(yaw), 0.88, 1.10)

    offset = cross - skew * down * correction
    sigma = width * ROTOR_DIAMETER_M
    deficit = peak * np.exp(-(offset**2) / (2.0 * sigma**2))

    # Nothing upstream of, or level with, the rotor is in its wake.
    return np.where(down <= _MIN_DOWNSTREAM_D * ROTOR_DIAMETER_M, 0.0, deficit)


class AnalyticWakeSimulator:
    """A closed-form :class:`WakeSimulator`, fast enough to drive a UI.

    Every public method funnels through one vectorised solver, so a batch of
    yaw settings costs a single pass over an ``(batch, turbines, turbines)``
    array rather than a Python loop.
    """

    def evaluate(
        self,
        layout: FarmLayout,
        conditions: AtmosphericConditions,
        yaw_batch: Sequence[YawSettings],
    ) -> list[FarmEvaluation]:
        """Simulate each yaw setting, returning results in the input order."""
        if not yaw_batch:
            return []
        for yaw in yaw_batch:
            if not yaw.matches(layout):
                raise ValueError(
                    f"yaw setting has {len(yaw.angles)} angles "
                    f"for a farm of {layout.n_turbines} turbines"
                )

        angles = np.array([yaw.angles for yaw in yaw_batch], dtype=np.float64)
        powers, _, _ = self._solve(layout, conditions, angles)
        freestream_w = float(power_mw(conditions.wind_speed)) * 1e6

        return [
            FarmEvaluation(
                conditions=conditions,
                yaw=yaw_batch[b],
                turbines=tuple(
                    TurbineResult(
                        index=i,
                        yaw_angle=float(angles[b, i]),
                        power_w=float(powers[b, i]) * 1e6,
                        freestream_power_w=freestream_w,
                    )
                    for i in range(layout.n_turbines)
                ),
            )
            for b in range(len(yaw_batch))
        ]

    def evaluate_detailed(
        self,
        layout: FarmLayout,
        conditions: AtmosphericConditions,
        yaw: YawSettings,
    ) -> DetailedEvaluation:
        """Evaluate one setting, keeping the pre-yaw power and the deficit.

        Same arithmetic as :meth:`evaluate`; it simply does not throw away the
        two quantities the interface needs to separate wake loss from yaw loss.
        """
        if not yaw.matches(layout):
            raise ValueError(
                f"yaw setting has {len(yaw.angles)} angles "
                f"for a farm of {layout.n_turbines} turbines"
            )

        angles = np.array([yaw.angles], dtype=np.float64)
        powers, unyawed, deficits = self._solve(layout, conditions, angles)
        freestream_w = float(power_mw(conditions.wind_speed)) * 1e6

        return DetailedEvaluation(
            conditions=conditions,
            yaw=yaw,
            turbines=tuple(
                DetailedTurbine(
                    index=i,
                    yaw_angle=float(angles[0, i]),
                    power_w=float(powers[0, i]) * 1e6,
                    freestream_power_w=freestream_w,
                    unyawed_power_w=float(unyawed[0, i]) * 1e6,
                    velocity_deficit=float(deficits[0, i]),
                )
                for i in range(layout.n_turbines)
            ),
        )

    def farm_power_grid(
        self,
        layout: FarmLayout,
        conditions: AtmosphericConditions,
        yaw_grid: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        """Farm power in watts for each row of ``yaw_grid``, as a bare array.

        The exhaustive search evaluates hundreds of thousands of candidates, and
        building a :class:`FarmEvaluation` for each one would cost far more than
        the arithmetic. This is the same solver without the domain models.
        """
        angles = np.asarray(yaw_grid, dtype=np.float64)
        if angles.ndim != 2 or angles.shape[1] != layout.n_turbines:
            raise ValueError(
                f"yaw_grid must have shape (candidates, {layout.n_turbines}), "
                f"got {angles.shape}"
            )
        powers, _, _ = self._solve(layout, conditions, angles)
        return powers.sum(axis=1) * 1e6

    def _solve(
        self,
        layout: FarmLayout,
        conditions: AtmosphericConditions,
        angles: NDArray[np.float64],
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
        """Return per-turbine ``(power_mw, unyawed_power_mw, deficit)``.

        Shapes are ``(batch, turbines)``. The intermediate deficit tensor is
        ``(batch, turbines, turbines)``: for each candidate, the wake every
        turbine casts on every other.
        """
        x = np.asarray(layout.x, dtype=np.float64)
        y = np.asarray(layout.y, dtype=np.float64)
        down_x, down_y, cross_x, cross_y = flow_unit_vectors(conditions.wind_direction)

        # Offsets from each wake source (axis 2) to each target rotor (axis 1).
        offset_x = x[:, None] - x[None, :]
        offset_y = y[:, None] - y[None, :]
        downstream = offset_x * down_x + offset_y * down_y
        crosswind = offset_x * cross_x + offset_y * cross_y

        deficits = single_wake_deficit(
            downstream[None, :, :],
            crosswind[None, :, :],
            angles[:, None, :],
            conditions.turbulence_intensity,
        )
        # A turbine does not wake itself.
        np.einsum("bii->bi", deficits)[...] = 0.0

        # Sum of squares: the convention FLORIS uses for combining wakes.
        combined = np.minimum(_MAX_DEFICIT, np.sqrt(np.sum(deficits**2, axis=2)))

        inflow = conditions.wind_speed * (1.0 - combined)
        unyawed = power_mw(inflow)
        powers = unyawed * np.cos(np.radians(angles)) ** _YAW_POWER_EXPONENT
        return powers, unyawed, combined
