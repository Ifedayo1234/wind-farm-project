"""Domain model validation and derived quantities."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from agentic_wind_farm.domain.models import (
    AtmosphericConditions,
    FarmEvaluation,
    FarmLayout,
    TurbineResult,
    YawSettings,
)


def test_layout_rejects_mismatched_coordinates():
    with pytest.raises(ValidationError):
        FarmLayout(x=(0.0, 500.0), y=(0.0,))


def test_layout_rejects_an_empty_farm():
    with pytest.raises(ValidationError):
        FarmLayout(x=(), y=())


@pytest.mark.parametrize(
    "kwargs",
    [
        {"wind_speed": -1.0},
        {"wind_speed": 8.0, "wind_direction": 360.0},
        {"wind_speed": 8.0, "turbulence_intensity": 1.5},
    ],
)
def test_conditions_reject_unphysical_values(kwargs: dict):
    with pytest.raises(ValidationError):
        AtmosphericConditions(**kwargs)


def test_yaw_settings_helpers():
    assert YawSettings.zeros(3).angles == (0.0, 0.0, 0.0)
    assert YawSettings.zeros(2).is_aligned

    single = YawSettings.single(3, index=1, angle=20.0)
    assert single.angles == (0.0, 20.0, 0.0)
    assert not single.is_aligned


def test_single_rejects_an_out_of_range_turbine():
    with pytest.raises(IndexError):
        YawSettings.single(2, index=5, angle=10.0)


def test_models_are_immutable():
    conditions = AtmosphericConditions(wind_speed=8.0)
    with pytest.raises(ValidationError):
        conditions.wind_speed = 12.0


def test_wake_loss_is_measured_against_freestream():
    waked = TurbineResult(
        index=1, yaw_angle=0.0, power_w=0.355e6, freestream_power_w=1.754e6
    )
    assert waked.wake_loss_percent == pytest.approx(79.8, abs=0.1)

    unwaked = TurbineResult(
        index=0, yaw_angle=0.0, power_w=1.754e6, freestream_power_w=1.754e6
    )
    assert unwaked.wake_loss_fraction == pytest.approx(0.0)


def test_wake_loss_is_zero_when_there_is_no_freestream_power():
    becalmed = TurbineResult(
        index=0, yaw_angle=0.0, power_w=0.0, freestream_power_w=0.0
    )
    assert becalmed.wake_loss_fraction == 0.0


def test_farm_evaluation_sums_its_turbines():
    evaluation = FarmEvaluation(
        conditions=AtmosphericConditions(wind_speed=8.0),
        yaw=YawSettings.zeros(2),
        turbines=(
            TurbineResult(
                index=0, yaw_angle=0.0, power_w=1.5e6, freestream_power_w=2.0e6
            ),
            TurbineResult(
                index=1, yaw_angle=0.0, power_w=0.5e6, freestream_power_w=2.0e6
            ),
        ),
    )

    assert evaluation.farm_power_mw == pytest.approx(2.0)
    assert evaluation.total_wake_loss_fraction == pytest.approx(0.5)
