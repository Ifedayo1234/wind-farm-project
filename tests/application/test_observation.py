"""Building and rendering the state description handed to an advisor."""

from __future__ import annotations

import pytest

from agentic_wind_farm.application.evaluation import evaluate_baseline
from agentic_wind_farm.application.observation import (
    build_observation,
    describe_observation,
)
from agentic_wind_farm.domain.constraints import YawConstraints
from agentic_wind_farm.domain.models import FarmLayout


def test_observation_identifies_the_waked_turbine(
    simulator, layout, conditions
):
    baseline = evaluate_baseline(simulator, layout, conditions)

    observation = build_observation(layout, baseline)

    assert observation.most_waked_turbines == (1,)
    assert observation.upstream_turbine == 0


def test_yaw_limits_are_carried_through_to_the_advisor(
    simulator, layout, conditions
):
    constraints = YawConstraints(min_deg=-15.0, max_deg=15.0)
    baseline = evaluate_baseline(simulator, layout, conditions)

    observation = build_observation(layout, baseline, constraints)

    assert observation.yaw_limits == (-15.0, 15.0)


def test_mismatched_layout_and_evaluation_are_rejected(
    simulator, layout, conditions
):
    baseline = evaluate_baseline(simulator, layout, conditions)
    bigger = FarmLayout(x=(0.0, 500.0, 1000.0), y=(0.0, 0.0, 0.0))

    with pytest.raises(ValueError, match="turbines"):
        build_observation(bigger, baseline)


def test_description_reports_the_quantities_the_readme_lists(
    simulator, layout, conditions
):
    baseline = evaluate_baseline(simulator, layout, conditions)
    observation = build_observation(layout, baseline)

    text = describe_observation(observation)

    assert "Wind speed" in text
    assert "Wind direction" in text
    assert "Turbulence intensity" in text
    assert "Turbine 0" in text and "Turbine 1" in text
    assert "wake loss" in text
    assert "Total farm power" in text
    assert "Most wake-affected turbines" in text
