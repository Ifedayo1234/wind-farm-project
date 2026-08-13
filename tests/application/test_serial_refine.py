"""Serial refine: near-optimal, and cheap enough to use at sixteen turbines.

Exhaustive search is the ground truth these tests measure against where that is
affordable. Where it is not -- which is the entire reason this class exists -- the
assertion is about cost and about not making things worse.
"""

from __future__ import annotations

import pytest

from agentic_wind_farm.application.serial_refine import SerialRefineOptimiser
from agentic_wind_farm.domain.constraints import YawConstraints
from agentic_wind_farm.domain.models import (
    AtmosphericConditions,
    FarmLayout,
    YawSettings,
)
from agentic_wind_farm.domain.ports import YawAdvisor
from agentic_wind_farm.infrastructure.analytic_simulator import AnalyticWakeSimulator
from agentic_wind_farm.interface.web.search import run_exhaustive

ONE_DEGREE = YawConstraints(step_deg=1.0)


@pytest.fixture
def analytic() -> AnalyticWakeSimulator:
    return AnalyticWakeSimulator()


def farm_power(simulator, layout, conditions, yaw) -> float:
    return simulator.evaluate(layout, conditions, [yaw])[0].farm_power_w


def test_it_satisfies_the_yaw_advisor_protocol(analytic: AnalyticWakeSimulator) -> None:
    """So ``run_advisor`` and ``score_advisor`` work on it unchanged."""
    assert isinstance(SerialRefineOptimiser(analytic), YawAdvisor)


def test_it_finds_the_reference_optimum(
    analytic: AnalyticWakeSimulator, layout: FarmLayout, conditions: AtmosphericConditions
) -> None:
    optimiser = SerialRefineOptimiser(analytic, ONE_DEGREE, adjustable=[0])

    yaw = optimiser.optimise(layout, conditions)

    assert yaw.angles[0] == pytest.approx(30.0)
    assert farm_power(analytic, layout, conditions, yaw) == pytest.approx(2.180e6, rel=0.001)


def test_it_agrees_with_the_exhaustive_search_where_that_is_affordable(
    analytic: AnalyticWakeSimulator, conditions: AtmosphericConditions
) -> None:
    """Three turbines is the largest farm both methods can do, so it is the only
    place they can be compared directly. They must not disagree -- including about
    the *sign*, which is why both use the same tie-break."""
    layout = FarmLayout(x=(0.0, 500.0, 1000.0), y=(0.0, 0.0, 0.0))
    optimiser = SerialRefineOptimiser(analytic, ONE_DEGREE, adjustable=[0, 1, 2])

    refined = optimiser.optimise(layout, conditions)
    exhaustive = list(
        run_exhaustive(
            analytic, layout, conditions, [0.0, 0.0, 0.0], [0, 1, 2], ONE_DEGREE, 226_981
        )
    )[-1].outcome

    assert exhaustive is not None
    assert refined.angles == pytest.approx(exhaustive.yaw.angles)


def test_it_costs_linearly_rather_than_exponentially(
    analytic: AnalyticWakeSimulator,
) -> None:
    """The whole point. Sixteen turbines exhaustively is 61**16 candidates."""
    row = FarmLayout(x=tuple(i * 400.0 for i in range(16)), y=(0.0,) * 16)
    optimiser = SerialRefineOptimiser(analytic, ONE_DEGREE)

    assert optimiser.candidates_evaluated(row) == 2 * 16 * 61


def test_it_scales_to_the_design_ceiling(
    analytic: AnalyticWakeSimulator, conditions: AtmosphericConditions
) -> None:
    row = FarmLayout(x=tuple(i * 400.0 for i in range(16)), y=(0.0,) * 16)
    optimiser = SerialRefineOptimiser(analytic, ONE_DEGREE)

    yaw = optimiser.optimise(row, conditions)
    aligned = YawSettings.zeros(16)

    assert farm_power(analytic, row, conditions, yaw) > farm_power(
        analytic, row, conditions, aligned
    )


def test_a_second_pass_is_at_least_as_good_as_the_first(
    analytic: AnalyticWakeSimulator, conditions: AtmosphericConditions
) -> None:
    """The turbines are coupled: yawing the leading machine changes what the one
    behind it should do, and a single pass fixes each angle before that is known."""
    layout = FarmLayout(x=(0.0, 500.0, 1000.0), y=(0.0, 60.0, 0.0))

    one = SerialRefineOptimiser(analytic, ONE_DEGREE, passes=1).optimise(layout, conditions)
    two = SerialRefineOptimiser(analytic, ONE_DEGREE, passes=2).optimise(layout, conditions)

    assert farm_power(analytic, layout, conditions, two) >= farm_power(
        analytic, layout, conditions, one
    ) - 1.0


def test_it_never_returns_a_setting_worse_than_doing_nothing(
    analytic: AnalyticWakeSimulator, conditions: AtmosphericConditions
) -> None:
    """Aligned is always in the grid, so a refined answer can only match or beat it.

    Worth asserting because a near-optimal method that could come out *behind* the
    baseline would be worse than useless as a reference.
    """
    layout = FarmLayout(x=(0.0, 0.0), y=(0.0, 500.0))  # nothing waked
    optimiser = SerialRefineOptimiser(analytic, ONE_DEGREE)

    yaw = optimiser.optimise(layout, conditions)

    assert farm_power(analytic, layout, conditions, yaw) >= farm_power(
        analytic, layout, conditions, YawSettings.zeros(2)
    ) - 1.0


def test_a_farm_with_nothing_waked_is_left_alone(
    analytic: AnalyticWakeSimulator, conditions: AtmosphericConditions
) -> None:
    """Side on to the flow there is no wake to move, so every yaw only costs."""
    layout = FarmLayout(x=(0.0, 0.0), y=(0.0, 500.0))

    yaw = SerialRefineOptimiser(analytic, ONE_DEGREE).optimise(layout, conditions)

    assert yaw.angles == pytest.approx((0.0, 0.0))


def test_turbines_outside_the_adjustable_set_keep_their_angle(
    analytic: AnalyticWakeSimulator, conditions: AtmosphericConditions
) -> None:
    """"Optimise these, leave the others alone" is what the control promises."""
    layout = FarmLayout(x=(0.0, 500.0), y=(0.0, 0.0))
    optimiser = SerialRefineOptimiser(analytic, ONE_DEGREE, adjustable=[0])

    yaw = optimiser.optimise(layout, conditions, held=[0.0, 12.0])

    assert yaw.angles[1] == pytest.approx(12.0)
    assert yaw.angles[0] != 0.0


def test_an_empty_adjustable_set_changes_nothing(
    analytic: AnalyticWakeSimulator, layout: FarmLayout, conditions: AtmosphericConditions
) -> None:
    optimiser = SerialRefineOptimiser(analytic, ONE_DEGREE, adjustable=[])

    assert optimiser.optimise(layout, conditions, held=[7.0, 3.0]).angles == pytest.approx(
        (7.0, 3.0)
    )


def test_the_recommendation_says_which_machines_it_moved(
    analytic: AnalyticWakeSimulator, layout: FarmLayout, conditions: AtmosphericConditions
) -> None:
    from agentic_wind_farm.application.observation import build_observation

    evaluation = analytic.evaluate(layout, conditions, [YawSettings.zeros(2)])[0]
    observation = build_observation(layout, evaluation, ONE_DEGREE)

    recommendation = SerialRefineOptimiser(
        analytic, ONE_DEGREE, adjustable=[0]
    ).recommend(observation)

    assert recommendation.target_turbines == (0,)
    assert recommendation.source == "sweep"
    assert "local maximum" in recommendation.rationale


def test_held_angles_of_the_wrong_length_are_refused(
    analytic: AnalyticWakeSimulator, layout: FarmLayout, conditions: AtmosphericConditions
) -> None:
    with pytest.raises(ValueError, match="3 angles"):
        SerialRefineOptimiser(analytic).optimise(layout, conditions, held=[0.0, 0.0, 0.0])


def test_it_refuses_to_run_no_passes(analytic: AnalyticWakeSimulator) -> None:
    with pytest.raises(ValueError, match="at least one pass"):
        SerialRefineOptimiser(analytic, passes=0)


def test_an_adjustable_index_outside_the_farm_is_refused(
    analytic: AnalyticWakeSimulator, layout: FarmLayout
) -> None:
    with pytest.raises(IndexError, match="outside farm"):
        SerialRefineOptimiser(analytic, adjustable=[5]).adjustable_indices(layout)
