"""End-to-end checks against the real FLORIS solver.

Marked slow because these run the wake model. They pin the numbers the layered
stack must reproduce for the two-turbine validation case, so a refactor that
quietly changes the physics is caught.
"""

from __future__ import annotations

import pytest

from agentic_wind_farm.application.evaluation import evaluate_baseline, run_advisor
from agentic_wind_farm.application.sweep_optimiser import SweepOptimiser
from agentic_wind_farm.domain.constraints import YawConstraints
from agentic_wind_farm.domain.models import (
    AtmosphericConditions,
    FarmLayout,
    YawSettings,
)
from agentic_wind_farm.infrastructure.floris_simulator import FlorisWakeSimulator

pytestmark = pytest.mark.slow

LAYOUT = FarmLayout(x=(0.0, 500.0), y=(0.0, 0.0))
CONDITIONS = AtmosphericConditions(
    wind_speed=8.0, wind_direction=270.0, turbulence_intensity=0.06
)


@pytest.fixture(scope="module")
def floris() -> FlorisWakeSimulator:
    return FlorisWakeSimulator()


def test_aligned_baseline_matches_the_reference_case(floris):
    baseline = evaluate_baseline(floris, LAYOUT, CONDITIONS)

    assert baseline.farm_power_mw == pytest.approx(2.109, abs=0.01)
    assert baseline.turbines[0].wake_loss_percent == pytest.approx(0.0, abs=0.1)
    assert baseline.turbines[1].wake_loss_percent == pytest.approx(79.8, abs=0.5)


def test_the_sweep_reproduces_the_known_optimum(floris):
    constraints = YawConstraints()
    sweep = SweepOptimiser(floris, constraints=constraints, adjustable=(0,))

    outcome = run_advisor(floris, sweep, LAYOUT, CONDITIONS, constraints)

    assert outcome.recommendation.yaw.angles[0] == pytest.approx(30.0)
    assert outcome.recommended.farm_power_mw == pytest.approx(2.180, abs=0.01)
    assert outcome.gain_percent == pytest.approx(3.37, abs=0.1)
    assert outcome.optimum_at_bound, "the optimum is clipped by the +30 limit"


def test_batched_evaluation_matches_one_at_a_time(floris):
    """The vectorised batch must be numerically identical to a loop."""
    angles = [-20.0, -10.0, 0.0, 10.0, 20.0, 30.0]
    batch = [YawSettings.single(2, index=0, angle=a) for a in angles]

    batched = floris.evaluate(LAYOUT, CONDITIONS, batch)
    one_by_one = [
        floris.evaluate(LAYOUT, CONDITIONS, [yaw])[0] for yaw in batch
    ]

    for fast, slow in zip(batched, one_by_one, strict=True):
        assert fast.farm_power_w == pytest.approx(slow.farm_power_w, rel=1e-12)


def test_results_come_back_in_the_order_they_were_requested(floris):
    angles = [15.0, -25.0, 0.0]
    batch = [YawSettings.single(2, index=0, angle=a) for a in angles]

    results = floris.evaluate(LAYOUT, CONDITIONS, batch)

    assert [r.yaw.angles[0] for r in results] == angles


def test_an_empty_batch_is_not_sent_to_the_solver(floris):
    assert floris.evaluate(LAYOUT, CONDITIONS, []) == []
