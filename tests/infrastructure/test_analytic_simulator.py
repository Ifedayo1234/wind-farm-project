"""The analytic simulator stands in for FLORIS, so its calibration is the point.

If these numbers drift, the interface starts showing plausible figures that no
longer correspond to anything the reference solver would report, which is worse
than being obviously wrong. The reference case is the two-turbine validation
case already pinned in ``test_floris_integration.py``: rotors 500 m apart in a
westerly, 8 m/s, 6 per cent turbulence.
"""

from __future__ import annotations

import numpy as np
import pytest

from agentic_wind_farm.domain.models import (
    AtmosphericConditions,
    FarmLayout,
    YawSettings,
)
from agentic_wind_farm.domain.ports import WakeSimulator
from agentic_wind_farm.infrastructure.analytic_simulator import (
    RATED_POWER_MW,
    AnalyticWakeSimulator,
    power_mw,
)


@pytest.fixture
def analytic() -> AnalyticWakeSimulator:
    return AnalyticWakeSimulator()


def test_it_satisfies_the_wake_simulator_protocol(
    analytic: AnalyticWakeSimulator,
) -> None:
    assert isinstance(analytic, WakeSimulator)


def test_the_aligned_reference_case_matches_the_floris_figures(
    analytic: AnalyticWakeSimulator,
    layout: FarmLayout,
    conditions: AtmosphericConditions,
) -> None:
    """The whole model exists to reproduce this one operating point."""
    evaluation = analytic.evaluate(layout, conditions, [YawSettings.zeros(2)])[0]
    upstream, downstream = evaluation.turbines

    assert upstream.power_mw == pytest.approx(1.754, abs=0.001)
    assert downstream.power_mw == pytest.approx(0.355, abs=0.001)
    assert downstream.wake_loss_percent == pytest.approx(79.8, abs=0.1)
    assert evaluation.farm_power_mw == pytest.approx(2.109, abs=0.001)
    assert evaluation.total_wake_loss_fraction == pytest.approx(0.399, abs=0.001)


def test_the_upstream_rotor_stands_in_undisturbed_flow(
    analytic: AnalyticWakeSimulator,
    layout: FarmLayout,
    conditions: AtmosphericConditions,
) -> None:
    evaluation = analytic.evaluate(layout, conditions, [YawSettings.zeros(2)])[0]
    assert evaluation.turbines[0].wake_loss_fraction == pytest.approx(0.0)


def test_the_best_single_turbine_yaw_sits_on_the_load_limit(
    analytic: AnalyticWakeSimulator,
    layout: FarmLayout,
    conditions: AtmosphericConditions,
) -> None:
    """Steering the upstream rotor to 30 degrees is worth 3.37 per cent.

    The optimum lands exactly on the structural limit, which is why the
    interface has to report "on the limit" rather than presenting it as plainly
    optimal.

    Only the magnitude is asserted. With the downstream rotor dead in line the
    deficit is even in yaw, so plus and minus thirty degrees tie to the last bit
    and which one ``max`` returns is decided by floating-point noise. The sign of
    the deflection is a real property and is tested against FLORIS on an
    off-axis layout instead, where it actually means something.
    """
    baseline = analytic.evaluate(layout, conditions, [YawSettings.zeros(2)])[0]
    angles = np.arange(-30.0, 30.001, 1.0)
    results = analytic.evaluate(
        layout, conditions, [YawSettings.single(2, 0, float(a)) for a in angles]
    )

    best = max(results, key=lambda evaluation: evaluation.farm_power_w)
    gain_percent = (
        (best.farm_power_w - baseline.farm_power_w) / baseline.farm_power_w * 100.0
    )

    assert abs(best.yaw.angles[0]) == pytest.approx(30.0)
    assert best.farm_power_mw == pytest.approx(2.180, abs=0.001)
    assert gain_percent == pytest.approx(3.37, abs=0.01)


def test_the_reference_case_is_blind_to_the_deflection_direction(
    analytic: AnalyticWakeSimulator,
    layout: FarmLayout,
    conditions: AtmosphericConditions,
) -> None:
    """Documenting the blind spot, so the sign is never "verified" here again.

    Equal and opposite yaw angles produce identical farm power when the rotors
    are collinear. That is why the design prototype's inverted deflection went
    unnoticed, and why the sign lives in the FLORIS cross-check instead.
    """
    positive, negative = analytic.evaluate(
        layout,
        conditions,
        [YawSettings.single(2, 0, 30.0), YawSettings.single(2, 0, -30.0)],
    )

    assert positive.farm_power_w == pytest.approx(negative.farm_power_w, rel=1e-12)


def test_positive_yaw_steers_the_wake_towards_negative_crosswind(
    analytic: AnalyticWakeSimulator,
    conditions: AtmosphericConditions,
) -> None:
    """The sign convention, stated once so a regression is obvious.

    In a westerly the flow runs towards positive x and the crosswind axis points
    towards positive y, so a rotor placed to the north is unshadowed by positive
    yaw on the machine in front of it.
    """
    offset_to_the_north = FarmLayout(x=(0.0, 500.0), y=(0.0, 60.0))

    steered_away, aligned, steered_into = analytic.evaluate(
        offset_to_the_north,
        conditions,
        [
            YawSettings.single(2, 0, 20.0),
            YawSettings.zeros(2),
            YawSettings.single(2, 0, -20.0),
        ],
    )

    assert steered_away.turbines[1].power_w > aligned.turbines[1].power_w
    assert steered_into.turbines[1].power_w < aligned.turbines[1].power_w


def test_steering_trades_upstream_power_for_a_larger_downstream_gain(
    analytic: AnalyticWakeSimulator,
    layout: FarmLayout,
    conditions: AtmosphericConditions,
) -> None:
    """The mechanism, at the design's documented +30 degree operating point."""
    detailed = analytic.evaluate_detailed(layout, conditions, YawSettings.single(2, 0, 30.0))
    upstream, downstream = detailed.turbines

    assert upstream.power_w / 1e6 == pytest.approx(1.340, abs=0.001)
    assert downstream.power_w / 1e6 == pytest.approx(0.840, abs=0.001)
    assert downstream.wake_loss_fraction == pytest.approx(0.521, abs=0.001)
    # The upstream machine gives up power, and the farm still comes out ahead.
    assert upstream.power_w < 1.754e6
    assert detailed.farm_power_w > 2.109e6


def test_the_wake_only_loss_excludes_the_cost_of_yawing(
    analytic: AnalyticWakeSimulator,
    layout: FarmLayout,
    conditions: AtmosphericConditions,
) -> None:
    """This is why ``evaluate_detailed`` exists at all.

    A yawed rotor in clean air loses power, but none of it to a wake. The
    domain's ``wake_loss_fraction`` cannot say so, because it only knows the
    delivered power; the detailed result can.
    """
    detailed = analytic.evaluate_detailed(layout, conditions, YawSettings.single(2, 0, 30.0))
    upstream = detailed.turbines[0]

    assert upstream.velocity_deficit == pytest.approx(0.0)
    assert upstream.wake_loss_fraction == pytest.approx(0.0)
    assert upstream.unyawed_power_w == pytest.approx(1.754e6, abs=1e3)
    # The delivered power is lower, and the difference is purely the yaw penalty.
    assert upstream.power_w < upstream.unyawed_power_w


def test_a_batch_returns_one_result_per_setting_in_the_input_order(
    analytic: AnalyticWakeSimulator,
    layout: FarmLayout,
    conditions: AtmosphericConditions,
) -> None:
    batch = [YawSettings(angles=(a, b)) for a in (-20.0, 0.0, 12.5) for b in (-5.0, 30.0)]
    results = analytic.evaluate(layout, conditions, batch)

    assert len(results) == len(batch)
    assert [result.yaw.angles for result in results] == [yaw.angles for yaw in batch]


def test_batching_gives_the_same_answer_as_evaluating_one_at_a_time(
    analytic: AnalyticWakeSimulator,
    layout: FarmLayout,
    conditions: AtmosphericConditions,
) -> None:
    """The batch axis must not leak between candidates.

    A vectorised solver that got its broadcasting wrong would still return
    plausible numbers, so this is the test that catches it.
    """
    batch = [YawSettings(angles=(a, b)) for a in (-30.0, -7.5, 0.0, 18.0) for b in (0.0, 25.0)]

    batched = [result.farm_power_w for result in analytic.evaluate(layout, conditions, batch)]
    one_at_a_time = [
        analytic.evaluate(layout, conditions, [yaw])[0].farm_power_w for yaw in batch
    ]

    assert batched == pytest.approx(one_at_a_time, abs=1e-9)


def test_the_bare_power_grid_agrees_with_the_full_evaluation(
    analytic: AnalyticWakeSimulator,
    layout: FarmLayout,
    conditions: AtmosphericConditions,
) -> None:
    """The search path skips the domain models, so it must not skip accuracy."""
    grid = np.array([[a, 0.0] for a in np.arange(-30.0, 30.001, 2.5)])

    via_grid = analytic.farm_power_grid(layout, conditions, grid)
    via_evaluate = [
        result.farm_power_w
        for result in analytic.evaluate(
            layout, conditions, [YawSettings(angles=(float(row[0]), float(row[1]))) for row in grid]
        )
    ]

    assert via_grid == pytest.approx(via_evaluate, abs=1e-9)


def test_a_turbine_with_nothing_upstream_of_it_loses_nothing(
    analytic: AnalyticWakeSimulator,
    conditions: AtmosphericConditions,
) -> None:
    """Side by side in a westerly, neither rotor is in the other's wake.

    The interface leans on this to decide there is no wake loss to recover, and
    to say so rather than offering a steering angle that can only lose power.
    """
    side_by_side = FarmLayout(x=(0.0, 0.0), y=(0.0, 500.0))
    evaluation = analytic.evaluate(side_by_side, conditions, [YawSettings.zeros(2)])[0]

    assert [turbine.wake_loss_fraction for turbine in evaluation.turbines] == pytest.approx(
        [0.0, 0.0]
    )


def test_the_wake_weakens_as_the_upstream_rotor_turns_away(
    analytic: AnalyticWakeSimulator,
    layout: FarmLayout,
    conditions: AtmosphericConditions,
) -> None:
    deficits = [
        analytic.evaluate_detailed(
            layout, conditions, YawSettings.single(2, 0, angle)
        ).turbines[1].velocity_deficit
        for angle in (0.0, 10.0, 20.0, 30.0)
    ]

    assert deficits == sorted(deficits, reverse=True)
    assert deficits[0] > deficits[-1]


@pytest.mark.parametrize("wind_speed", [3.0, 8.0, 12.0, 25.0])
def test_the_combined_deficit_never_implies_a_stalled_rotor(
    analytic: AnalyticWakeSimulator, wind_speed: float
) -> None:
    """Sixteen turbines in a line stack a lot of wakes on the last one.

    Sum-of-squares superposition has to stay capped, or the Gaussian tails add
    up to a rotor in still air.
    """
    row = FarmLayout(x=tuple(i * 300.0 for i in range(16)), y=(0.0,) * 16)
    conditions = AtmosphericConditions(
        wind_speed=wind_speed, wind_direction=270.0, turbulence_intensity=0.06
    )

    detailed = analytic.evaluate_detailed(row, conditions, YawSettings.zeros(16))

    assert all(0.0 <= turbine.velocity_deficit <= 0.95 for turbine in detailed.turbines)


def test_no_turbine_produces_below_cut_in_or_above_rated(
    analytic: AnalyticWakeSimulator,
    layout: FarmLayout,
) -> None:
    below = AtmosphericConditions(
        wind_speed=2.9, wind_direction=270.0, turbulence_intensity=0.06
    )
    assert analytic.evaluate(layout, below, [YawSettings.zeros(2)])[0].farm_power_w == 0.0

    at_rated = AtmosphericConditions(
        wind_speed=20.0, wind_direction=270.0, turbulence_intensity=0.06
    )
    evaluation = analytic.evaluate(layout, at_rated, [YawSettings.zeros(2)])[0]
    assert evaluation.turbines[0].power_mw == pytest.approx(RATED_POWER_MW)


def test_a_deeply_waked_rotor_still_runs_above_the_freestream_cut_out(
    analytic: AnalyticWakeSimulator,
    layout: FarmLayout,
) -> None:
    """Deliberate, and worth pinning so nobody "corrects" it.

    Above cut-out an exposed rotor shuts down, but one sitting in a strong wake
    sees a slower inflow that is still inside its operating window, so it keeps
    producing. The reference prototype behaves the same way.
    """
    storm = AtmosphericConditions(
        wind_speed=25.1, wind_direction=270.0, turbulence_intensity=0.06
    )
    evaluation = analytic.evaluate(layout, storm, [YawSettings.zeros(2)])[0]
    exposed, sheltered = evaluation.turbines

    assert exposed.power_w == 0.0
    assert sheltered.power_w > 0.0


def test_the_power_curve_is_zero_outside_the_operating_window() -> None:
    assert power_mw(2.999) == pytest.approx(0.0)
    assert power_mw(3.0) > 0.0
    assert power_mw(25.0) > 0.0
    assert power_mw(25.001) == pytest.approx(0.0)


def test_a_yaw_setting_of_the_wrong_length_is_refused(
    analytic: AnalyticWakeSimulator,
    layout: FarmLayout,
    conditions: AtmosphericConditions,
) -> None:
    with pytest.raises(ValueError, match="3 angles"):
        analytic.evaluate(layout, conditions, [YawSettings(angles=(0.0, 0.0, 0.0))])


def test_an_empty_batch_is_not_an_error(
    analytic: AnalyticWakeSimulator,
    layout: FarmLayout,
    conditions: AtmosphericConditions,
) -> None:
    assert analytic.evaluate(layout, conditions, []) == []
