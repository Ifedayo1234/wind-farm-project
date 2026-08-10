"""The exhaustive search, exercised against the analytic fake simulator."""

from __future__ import annotations

import pytest

from agentic_wind_farm.application.evaluation import evaluate_baseline
from agentic_wind_farm.application.observation import build_observation
from agentic_wind_farm.application.sweep_optimiser import (
    SearchTooLargeError,
    SweepOptimiser,
)
from agentic_wind_farm.domain.constraints import YawConstraints
from agentic_wind_farm.domain.ports import YawAdvisor


def _observe(simulator, layout, conditions, constraints):
    baseline = evaluate_baseline(simulator, layout, conditions)
    return build_observation(layout, baseline, constraints)


def test_sweep_optimiser_satisfies_the_advisor_port(simulator):
    assert isinstance(SweepOptimiser(simulator), YawAdvisor)


def test_the_whole_sweep_is_one_batched_simulator_call(
    simulator, layout, conditions
):
    """The batch API is what makes the search fast; a loop would defeat it."""
    optimiser = SweepOptimiser(simulator, adjustable=(0,))
    simulator.calls.clear()

    optimiser.search(layout, conditions)

    assert simulator.calls == [61], "expected a single call of 61 candidates"


def test_sweep_finds_the_interior_optimum(simulator, layout, conditions):
    constraints = YawConstraints()
    optimiser = SweepOptimiser(simulator, constraints=constraints, adjustable=(0,))

    recommendation = optimiser.recommend(
        _observe(simulator, layout, conditions, constraints)
    )

    best_yaw = recommendation.yaw.angles[0]
    assert 15.0 <= best_yaw <= 25.0, f"unexpected optimum at {best_yaw}"
    assert recommendation.source == "sweep"
    assert recommendation.target_turbines == (0,)
    assert not optimiser.optimum_at_bound(layout, recommendation)


def test_yaw_steering_beats_leaving_the_rotors_aligned(
    simulator, layout, conditions
):
    optimiser = SweepOptimiser(simulator, adjustable=(0,))
    best, _ = optimiser.search(layout, conditions)
    baseline = evaluate_baseline(simulator, layout, conditions)

    assert best.farm_power_w > baseline.farm_power_w


def test_a_clipped_optimum_is_reported_as_being_on_a_bound(
    simulator, layout, conditions
):
    """A range too narrow to contain the optimum must not look optimal."""
    constraints = YawConstraints(min_deg=-5.0, max_deg=5.0, step_deg=1.0)
    optimiser = SweepOptimiser(simulator, constraints=constraints, adjustable=(0,))

    recommendation = optimiser.recommend(
        _observe(simulator, layout, conditions, constraints)
    )

    assert recommendation.yaw.angles[0] == 5.0
    assert optimiser.optimum_at_bound(layout, recommendation)


def test_only_adjustable_turbines_are_yawed(simulator, layout, conditions):
    constraints = YawConstraints()
    optimiser = SweepOptimiser(simulator, constraints=constraints, adjustable=(0,))

    recommendation = optimiser.recommend(
        _observe(simulator, layout, conditions, constraints)
    )

    assert recommendation.yaw.angles[1] == 0.0


def test_sweeping_both_turbines_leaves_the_downstream_one_aligned(
    simulator, layout, conditions
):
    """With nothing behind it, yawing turbine 1 only costs power."""
    constraints = YawConstraints(min_deg=-30.0, max_deg=30.0, step_deg=5.0)
    optimiser = SweepOptimiser(simulator, constraints=constraints)

    recommendation = optimiser.recommend(
        _observe(simulator, layout, conditions, constraints)
    )

    assert recommendation.yaw.angles[1] == 0.0


def test_an_oversized_search_is_refused_rather_than_attempted(simulator):
    from agentic_wind_farm.domain.models import FarmLayout

    layout = FarmLayout(x=(0.0, 500.0, 1000.0), y=(0.0, 0.0, 0.0))
    optimiser = SweepOptimiser(simulator, max_candidates=5_000)

    with pytest.raises(SearchTooLargeError, match="226,981"):
        optimiser.candidates(layout)


def test_adjustable_index_outside_the_farm_is_rejected(simulator, layout):
    with pytest.raises(IndexError):
        SweepOptimiser(simulator, adjustable=(7,)).candidates(layout)
