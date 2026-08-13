"""How far the analytic stand-in can be trusted against the real solver.

Marked slow because these run FLORIS. The point is not that the two models
agree everywhere -- they do not, and this file records where they part company
so nobody mistakes the stand-in for the reference.

What is asserted is what actually holds: exact agreement at the calibration
point, agreement on the *direction* of wake deflection, and agreement that a
farm with nothing waked has nothing to gain. Farm-power magnitude away from the
calibration point is deliberately given a loose tolerance, because it drifts by
up to ten per cent and pretending otherwise would be a test written to fail.

The deflection-sign test is the reason this file exists. The design prototype
deflected wakes the wrong way, and the two-turbine reference case cannot see it:
with the downstream rotor dead in line the deficit is even in yaw, so plus and
minus thirty degrees tie exactly. Only an off-axis layout exposes it.
"""

from __future__ import annotations

import pytest

from agentic_wind_farm.domain.models import (
    AtmosphericConditions,
    FarmLayout,
    YawSettings,
)
from agentic_wind_farm.infrastructure.analytic_simulator import AnalyticWakeSimulator
from agentic_wind_farm.infrastructure.floris_simulator import FlorisWakeSimulator

pytestmark = pytest.mark.slow

REFERENCE_LAYOUT = FarmLayout(x=(0.0, 500.0), y=(0.0, 0.0))
# The downstream rotor pushed off the flow axis, so that the sign of the
# deflection changes the answer.
OFFSET_LAYOUT = FarmLayout(x=(0.0, 500.0), y=(0.0, 60.0))
REFERENCE_CONDITIONS = AtmosphericConditions(
    wind_speed=8.0, wind_direction=270.0, turbulence_intensity=0.06
)


@pytest.fixture(scope="module")
def floris() -> FlorisWakeSimulator:
    return FlorisWakeSimulator()


@pytest.fixture(scope="module")
def analytic() -> AnalyticWakeSimulator:
    return AnalyticWakeSimulator()


def test_the_two_models_agree_at_the_calibration_point(analytic, floris) -> None:
    aligned = [YawSettings.zeros(2)]

    approximate = analytic.evaluate(REFERENCE_LAYOUT, REFERENCE_CONDITIONS, aligned)[0]
    reference = floris.evaluate(REFERENCE_LAYOUT, REFERENCE_CONDITIONS, aligned)[0]

    assert approximate.farm_power_mw == pytest.approx(reference.farm_power_mw, rel=0.005)
    for approximate_turbine, reference_turbine in zip(
        approximate.turbines, reference.turbines, strict=True
    ):
        assert approximate_turbine.power_mw == pytest.approx(
            reference_turbine.power_mw, rel=0.01
        )


def test_the_two_models_agree_on_the_value_of_steering_at_that_point(
    analytic, floris
) -> None:
    candidates = [YawSettings.single(2, 0, float(angle)) for angle in range(-30, 31, 5)]

    def best_gain(simulator) -> tuple[float, float]:
        results = simulator.evaluate(REFERENCE_LAYOUT, REFERENCE_CONDITIONS, candidates)
        aligned = next(r for r in results if r.yaw.angles[0] == 0.0)
        best = max(results, key=lambda result: result.farm_power_w)
        gain = (best.farm_power_w - aligned.farm_power_w) / aligned.farm_power_w * 100.0
        return abs(best.yaw.angles[0]), gain

    approximate_angle, approximate_gain = best_gain(analytic)
    reference_angle, reference_gain = best_gain(floris)

    assert approximate_angle == pytest.approx(reference_angle)
    assert approximate_gain == pytest.approx(reference_gain, abs=0.1)


def test_both_models_deflect_the_wake_in_the_same_direction(analytic, floris) -> None:
    """Positive yaw must unshadow a rotor sitting to the north of the wake.

    This is the test the design prototype would have failed. If the sign flips,
    the interface recommends steering *into* the machine it is trying to spare,
    and draws the plume bending the wrong way.
    """
    candidates = [YawSettings.single(2, 0, float(angle)) for angle in (-20.0, 0.0, 20.0)]

    def downstream_power(simulator) -> list[float]:
        return [
            result.turbines[1].power_mw
            for result in simulator.evaluate(
                OFFSET_LAYOUT, REFERENCE_CONDITIONS, candidates
            )
        ]

    approximate = downstream_power(analytic)
    reference = downstream_power(floris)

    # Both must rank the three angles the same way, and both must prefer +20.
    assert approximate.index(max(approximate)) == reference.index(max(reference)) == 2
    assert approximate[2] > approximate[1] > approximate[0]
    assert reference[2] > reference[1] > reference[0]


def test_both_models_pick_the_same_steering_direction_off_axis(analytic, floris) -> None:
    candidates = [YawSettings.single(2, 0, float(angle)) for angle in range(-30, 31, 5)]

    def best_angle(simulator) -> float:
        results = simulator.evaluate(OFFSET_LAYOUT, REFERENCE_CONDITIONS, candidates)
        return max(results, key=lambda result: result.farm_power_w).yaw.angles[0]

    assert best_angle(analytic) > 0.0
    assert best_angle(floris) > 0.0


@pytest.mark.parametrize("wind_direction", [180.0, 250.0])
def test_both_models_agree_when_nothing_is_waked(
    analytic, floris, wind_direction: float
) -> None:
    """With the rotors side on to the flow there is no wake loss to recover.

    The interface says so rather than offering an angle, so both models need to
    agree there is nothing on the table.
    """
    conditions = AtmosphericConditions(
        wind_speed=8.0, wind_direction=wind_direction, turbulence_intensity=0.06
    )
    aligned = [YawSettings.zeros(2)]

    approximate = analytic.evaluate(REFERENCE_LAYOUT, conditions, aligned)[0]
    reference = floris.evaluate(REFERENCE_LAYOUT, conditions, aligned)[0]

    assert approximate.farm_power_mw == pytest.approx(reference.farm_power_mw, rel=0.01)
    assert approximate.total_wake_loss_fraction == pytest.approx(0.0, abs=0.01)
    assert reference.total_wake_loss_fraction == pytest.approx(0.0, abs=0.01)


@pytest.mark.parametrize(
    ("wind_speed", "turbulence_intensity"),
    [(6.0, 0.06), (8.0, 0.10), (11.0, 0.06)],
)
def test_the_stand_in_stays_within_ten_per_cent_away_from_calibration(
    analytic, floris, wind_speed: float, turbulence_intensity: float
) -> None:
    """The honest bound, measured rather than hoped for.

    Ten per cent is far too loose for a result anyone would publish, which is
    the point: this model exists to make the interface responsive, and the
    numbers become trustworthy only when FLORIS is wired in behind the same port.
    """
    conditions = AtmosphericConditions(
        wind_speed=wind_speed,
        wind_direction=270.0,
        turbulence_intensity=turbulence_intensity,
    )
    aligned = [YawSettings.zeros(2)]

    approximate = analytic.evaluate(REFERENCE_LAYOUT, conditions, aligned)[0]
    reference = floris.evaluate(REFERENCE_LAYOUT, conditions, aligned)[0]

    assert approximate.farm_power_mw == pytest.approx(reference.farm_power_mw, rel=0.10)
