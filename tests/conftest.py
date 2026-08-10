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
