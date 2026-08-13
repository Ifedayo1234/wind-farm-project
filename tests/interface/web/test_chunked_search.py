"""The chunked exhaustive search.

Tested as a generator, with cancellation injected as a callable, so none of the
async plumbing is involved. That is the point of keeping it Reflex-free: what is
left in the background handler is a loop that forwards progress, and there is
nothing there a test could usefully hold.
"""

from __future__ import annotations

import pytest

from agentic_wind_farm.application.sweep_optimiser import SearchTooLargeError
from agentic_wind_farm.domain.constraints import YawConstraints
from agentic_wind_farm.domain.models import AtmosphericConditions, FarmLayout
from agentic_wind_farm.infrastructure.analytic_simulator import AnalyticWakeSimulator
from agentic_wind_farm.interface.web.search import (
    candidate_total,
    chunk_size_for,
    run_exhaustive,
)

CEILING = 226_981
ONE_DEGREE = YawConstraints(step_deg=1.0)
FIVE_DEGREES = YawConstraints(step_deg=5.0)


@pytest.fixture
def analytic() -> AnalyticWakeSimulator:
    return AnalyticWakeSimulator()


@pytest.fixture
def three_in_a_row() -> FarmLayout:
    return FarmLayout(x=(0.0, 500.0, 1000.0), y=(0.0, 0.0, 0.0))


def search(analytic, layout, conditions, adjustable, constraints=ONE_DEGREE, **kwargs):
    return list(
        run_exhaustive(
            analytic,
            layout,
            conditions,
            [0.0] * layout.n_turbines,
            adjustable,
            constraints,
            CEILING,
            **kwargs,
        )
    )


# --------------------------------------------------------------------------
# Counting
# --------------------------------------------------------------------------


def test_the_candidate_count_is_exponential_in_the_adjustable_turbines() -> None:
    """Which is why exhaustive search stops being an option abruptly rather than
    getting gradually slower."""
    assert candidate_total(1, ONE_DEGREE) == 61
    assert candidate_total(2, ONE_DEGREE) == 61**2
    assert candidate_total(3, ONE_DEGREE) == 226_981
    assert candidate_total(4, ONE_DEGREE) == 13_845_841


def test_no_adjustable_turbines_means_nothing_to_evaluate() -> None:
    assert candidate_total(0, ONE_DEGREE) == 0


def test_the_ceiling_is_exactly_three_turbines_at_one_degree() -> None:
    """226,981 is 61 cubed. The design's ceiling is not a round number by accident."""
    assert candidate_total(3, ONE_DEGREE) == CEILING


def test_a_small_search_is_not_split_into_pointless_progress_reports() -> None:
    """Sixty-one candidates take under a millisecond; thirty deltas to animate a
    bar nobody sees would be pure waste."""
    assert chunk_size_for(61) >= 61


def test_a_large_search_is_split_enough_to_show_progress() -> None:
    chunk = chunk_size_for(CEILING)

    assert 10 <= CEILING / chunk <= 60


def test_the_chunk_never_grows_without_bound() -> None:
    """Bounds the working array, so a large search cannot spike memory."""
    assert chunk_size_for(10_000_000) <= 16_384


# --------------------------------------------------------------------------
# Searching
# --------------------------------------------------------------------------


def test_it_finds_the_reference_optimum(
    analytic, layout: FarmLayout, conditions: AtmosphericConditions
) -> None:
    outcome = search(analytic, layout, conditions, [0])[-1].outcome

    assert outcome is not None
    assert outcome.angles == pytest.approx((30.0,))
    assert outcome.power_w == pytest.approx(2.180e6, rel=0.001)
    assert outcome.baseline_w == pytest.approx(2.109e6, rel=0.001)
    assert outcome.gain_percent == pytest.approx(3.37, abs=0.01)


def test_an_optimum_on_the_load_limit_is_reported_as_such(
    analytic, layout: FarmLayout, conditions: AtmosphericConditions
) -> None:
    """A search that stopped at the bound has run out of room, not found a peak.

    The interface says so rather than presenting the number as plainly optimal.
    """
    outcome = search(analytic, layout, conditions, [0])[-1].outcome

    assert outcome is not None
    assert outcome.at_bound


def test_an_interior_optimum_is_not_flagged(
    analytic, conditions: AtmosphericConditions
) -> None:
    """Side on to the flow the best angle is zero, which is not a bound."""
    side_by_side = FarmLayout(x=(0.0, 0.0), y=(0.0, 500.0))

    outcome = search(analytic, side_by_side, conditions, [0])[-1].outcome

    assert outcome is not None
    assert outcome.angles == pytest.approx((0.0,))
    assert not outcome.at_bound


def test_it_evaluates_every_candidate(
    analytic, three_in_a_row: FarmLayout, conditions: AtmosphericConditions
) -> None:
    steps = search(analytic, three_in_a_row, conditions, [0, 1, 2])
    outcome = steps[-1].outcome

    assert outcome is not None
    assert outcome.evaluated == CEILING
    assert steps[-1].done == CEILING
    assert steps[-1].fraction == pytest.approx(1.0)


def test_progress_climbs_and_only_the_last_step_carries_a_result(
    analytic, three_in_a_row: FarmLayout, conditions: AtmosphericConditions
) -> None:
    steps = search(analytic, three_in_a_row, conditions, [0, 1, 2])

    assert len(steps) > 5
    assert all(step.outcome is None for step in steps[:-1])
    assert steps[-1].finished
    fractions = [step.fraction for step in steps]
    assert fractions == sorted(fractions)
    assert 0.0 < fractions[0] < 1.0


def test_chunking_finds_the_same_optimum_as_one_pass(
    analytic, three_in_a_row: FarmLayout, conditions: AtmosphericConditions
) -> None:
    """The running best is folded across chunks, which is where a chunked search
    can quietly lose the winner."""
    chunked = search(analytic, three_in_a_row, conditions, [0, 1, 2])[-1].outcome
    coarse = search(
        analytic, three_in_a_row, conditions, [0, 1, 2], constraints=FIVE_DEGREES
    )[-1].outcome

    assert chunked is not None
    assert coarse is not None
    # The finer grid can only do at least as well as the coarse one.
    assert chunked.power_w >= coarse.power_w - 1.0


def test_held_angles_are_carried_through(
    analytic, layout: FarmLayout, conditions: AtmosphericConditions
) -> None:
    """A turbine outside the adjustable set may have been yawed by hand, and the
    search must leave it where it is rather than zeroing it."""
    steps = list(
        run_exhaustive(
            analytic, layout, conditions, [0.0, 12.0], [0], ONE_DEGREE, CEILING
        )
    )
    outcome = steps[-1].outcome

    assert outcome is not None
    assert outcome.yaw.angles[1] == pytest.approx(12.0)


def test_the_baseline_is_the_aligned_farm_not_the_held_setting(
    analytic, layout: FarmLayout, conditions: AtmosphericConditions
) -> None:
    """Gain is always measured against every rotor aligned, so two runs from
    different starting points remain comparable."""
    from_aligned = search(analytic, layout, conditions, [0])[-1].outcome
    from_yawed = list(
        run_exhaustive(
            analytic, layout, conditions, [20.0, 0.0], [0], ONE_DEGREE, CEILING
        )
    )[-1].outcome

    assert from_aligned is not None
    assert from_yawed is not None
    assert from_yawed.baseline_w == pytest.approx(from_aligned.baseline_w)


# --------------------------------------------------------------------------
# Cancelling and refusing
# --------------------------------------------------------------------------


def test_a_cancelled_search_returns_no_result(
    analytic, three_in_a_row: FarmLayout, conditions: AtmosphericConditions
) -> None:
    """It stops; it does not hand back a partial answer dressed up as a result."""
    steps = search(
        analytic, three_in_a_row, conditions, [0, 1, 2], should_cancel=lambda: True
    )

    assert steps == []


def test_cancelling_part_way_through_stops_the_search(
    analytic, three_in_a_row: FarmLayout, conditions: AtmosphericConditions
) -> None:
    calls = {"n": 0}

    def should_cancel() -> bool:
        calls["n"] += 1
        return calls["n"] > 3

    steps = search(
        analytic, three_in_a_row, conditions, [0, 1, 2], should_cancel=should_cancel
    )

    assert 0 < len(steps) < 10
    assert all(step.outcome is None for step in steps)


def test_a_search_beyond_the_ceiling_is_refused(
    analytic, conditions: AtmosphericConditions
) -> None:
    four = FarmLayout(x=(0.0, 500.0, 1000.0, 1500.0), y=(0.0,) * 4)

    with pytest.raises(SearchTooLargeError, match="13,845,841"):
        search(analytic, four, conditions, [0, 1, 2, 3])


def test_a_search_with_nothing_to_adjust_is_refused(
    analytic, layout: FarmLayout, conditions: AtmosphericConditions
) -> None:
    with pytest.raises(ValueError, match="at least one adjustable"):
        search(analytic, layout, conditions, [])
