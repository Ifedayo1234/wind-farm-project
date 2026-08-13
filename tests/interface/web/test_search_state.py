"""The search budget, and the reference-optimum card.

The async orchestration is not tested here: it holds a state lock and forwards
progress, and there is nothing in it a test could usefully hold. What is tested is
everything either side -- the budget arithmetic that tells you whether a search is
affordable *before* you start it, and the two helpers the handler calls to set up
and to record.
"""

from __future__ import annotations

import pytest

from agentic_wind_farm.interface.web.state import YAW_STEPS, SearchState, WorkbenchState


def _plan_and_run(search: SearchState):
    """Do what the background handler does, minus the locking."""
    plan = search._search_plan()
    assert plan is not None
    if plan["method"] == "serial":
        return plan["serial"](), None
    outcome = list(plan["exhaustive"]())[-1].outcome
    assert outcome is not None
    return outcome.yaw, outcome


# --------------------------------------------------------------------------
# Budget
# --------------------------------------------------------------------------


def test_the_default_budget_is_comfortably_affordable(search: SearchState) -> None:
    assert search.yaw_step == 5.0
    assert search.candidate_count == 13
    assert search.budget_chip == "feasible"
    assert search.budget_colour == "var(--stat-good)"
    assert not search.budget_over_ceiling


def test_the_step_label_drops_a_pointless_decimal(search: SearchState) -> None:
    search.set_step_index(1)
    assert search.yaw_step_label == "1°"

    search.set_step_index(0)
    assert search.yaw_step_label == "0.5°"


@pytest.mark.parametrize("index", range(len(YAW_STEPS)))
def test_every_step_on_the_slider_is_reachable(search: SearchState, index: int) -> None:
    search.set_step_index(index)

    assert search.yaw_step == YAW_STEPS[index]


def test_a_step_index_off_the_end_is_clamped(search: SearchState) -> None:
    search.step_index = 99

    assert search.yaw_step == YAW_STEPS[-1]


def test_three_turbines_at_one_degree_lands_exactly_on_the_ceiling(
    workbench: WorkbenchState, search: SearchState
) -> None:
    """226,981 is 61 cubed. It is affordable, and one more turbine is not."""
    workbench.load_preset("grid4")
    search.adjustable_ids = [t.id for t in workbench.turbines[:3]]
    search.set_step_index(1)

    assert search.candidate_count == 226_981
    assert not search.budget_over_ceiling
    assert search.budget_chip == "slow but feasible"
    assert search.budget_colour == "var(--stat-warn)"
    assert not search.run_disabled


def test_a_finer_step_puts_the_search_out_of_reach(
    workbench: WorkbenchState, search: SearchState
) -> None:
    workbench.load_preset("grid4")
    search.adjustable_ids = [t.id for t in workbench.turbines[:3]]
    search.set_step_index(0)

    assert search.candidate_count == 1_771_561
    assert search.budget_over_ceiling
    assert search.budget_chip == "over the ceiling"
    assert search.budget_colour == "var(--stat-crit)"
    assert search.run_disabled
    assert "1,771,561" in search.budget_over_text
    assert "226,981" in search.budget_over_text


def test_serial_refine_is_offered_even_past_the_ceiling(
    workbench: WorkbenchState, search: SearchState
) -> None:
    """The ceiling is a property of exhaustive search, not of the farm.

    Serial refine is the way out the callout names, so it must still be runnable.
    """
    workbench.load_preset("grid4")
    search.adjustable_ids = [t.id for t in workbench.turbines]
    search.set_step_index(0)
    assert search.budget_over_ceiling
    assert search.run_disabled

    search.choose_method("serial")

    assert not search.run_disabled


def test_a_search_with_nothing_to_adjust_cannot_be_started(
    search: SearchState,
) -> None:
    search.adjust_none()

    assert search.run_disabled
    assert search.candidate_count == 0
    assert search._search_plan() is None


# --------------------------------------------------------------------------
# The adjustable set
# --------------------------------------------------------------------------


def test_the_chips_show_which_machines_the_search_may_move(search: SearchState) -> None:
    chips = search.adjustable_chips

    assert [chip["name"] for chip in chips] == ["T0", "T1"]
    assert chips[0]["colour"] == "var(--steer)"
    assert chips[1]["colour"] == "var(--ink-3)"


def test_a_chip_toggles_its_machine(search: SearchState) -> None:
    search.toggle_adjustable(1)
    assert search.adjustable_ids == [0, 1]

    search.toggle_adjustable(0)
    assert search.adjustable_ids == [1]


def test_all_and_none_are_shortcuts_for_the_obvious_thing(
    search: SearchState,
) -> None:
    search.adjust_all()
    assert len(search.adjustable_ids) == 2

    search.adjust_none()
    assert search.adjustable_ids == []


# --------------------------------------------------------------------------
# Method choice
# --------------------------------------------------------------------------


def test_each_method_explains_its_own_trade_off(search: SearchState) -> None:
    """The choice changes what a captured percentage means, so it is not silent."""
    assert search.is_exhaustive
    assert "dies past three" in search.method_blurb
    assert search.run_label == "Run exhaustive search"

    search.choose_method("serial")

    assert not search.is_exhaustive
    assert "scales to sixteen" in search.method_blurb
    assert search.run_label == "Run serial refine"


# --------------------------------------------------------------------------
# Results
# --------------------------------------------------------------------------


def test_a_completed_search_reports_what_it_found(
    search: SearchState,
) -> None:
    search.set_step_index(1)
    yaw, outcome = _plan_and_run(search)

    search._record_result(yaw, 0.048, outcome)

    assert search.has_result
    assert search.result_angles == "T0 +30.0°"
    assert search.result_power == "2.180 MW"
    assert search.result_gain == "+3.37%"
    assert search.result_gain_positive
    assert search.result_elapsed == "48 ms"
    assert search.result_method == "exhaustive"
    assert search.result_at_bound


def test_a_slow_search_is_timed_in_seconds(search: SearchState) -> None:
    search.set_step_index(1)
    yaw, outcome = _plan_and_run(search)

    search._record_result(yaw, 2.5, outcome)

    assert search.result_elapsed == "2.50 s"


def test_the_reported_power_is_re_simulated_from_the_winning_setting(
    workbench: WorkbenchState, search: SearchState
) -> None:
    """Never present a predicted number as a measured one.

    The same discipline ``run_advisor`` applies to an advisor's proposal: the card
    reports what the farm would actually make, from the same call the rest of the
    interface uses.
    """
    search.set_step_index(1)
    yaw, outcome = _plan_and_run(search)
    search._record_result(yaw, 0.05, outcome)

    search.apply_result()

    assert search.result_power == f"{workbench._snapshot.farm_mw:.3f} MW"


def test_applying_the_result_moves_the_farm_onto_it(
    workbench: WorkbenchState, search: SearchState
) -> None:
    search.set_step_index(1)
    yaw, outcome = _plan_and_run(search)
    search._record_result(yaw, 0.05, outcome)
    assert workbench._snapshot.gain_percent == pytest.approx(0.0)

    search.apply_result()

    assert workbench._snapshot.gain_percent == pytest.approx(3.37, abs=0.01)
    assert workbench.turbines[0].yaw == pytest.approx(30.0)


def test_applying_a_result_drags_the_sliders_along(
    workbench: WorkbenchState, search: SearchState
) -> None:
    search.set_step_index(1)
    yaw, outcome = _plan_and_run(search)
    search._record_result(yaw, 0.05, outcome)
    before = workbench.control_epoch

    search.apply_result()

    assert workbench.control_epoch > before


def test_applying_with_no_result_does_nothing(
    workbench: WorkbenchState, search: SearchState
) -> None:
    search.apply_result()

    assert workbench.turbines[0].yaw == 0.0


@pytest.mark.parametrize(
    "change",
    [
        lambda s: s.set_step_index(2),
        lambda s: s.choose_method("serial"),
        lambda s: s.toggle_adjustable(1),
        lambda s: s.adjust_all(),
        lambda s: s.adjust_none(),
    ],
)
def test_changing_the_setup_discards_a_stale_result(
    search: SearchState, change
) -> None:
    """A result belongs to the setup that produced it. Leaving it on screen after
    the step or the adjustable set moved would invite reading it as the answer to
    the new question."""
    search.set_step_index(1)
    yaw, outcome = _plan_and_run(search)
    search._record_result(yaw, 0.05, outcome)
    assert search.has_result

    change(search)

    assert not search.has_result


def test_serial_refine_records_a_result_too(
    workbench: WorkbenchState, search: SearchState
) -> None:
    workbench.load_layout([(0.0, 0.0), (500.0, 0.0), (1000.0, 0.0)], [0, 1, 2])
    search.choose_method("serial")
    search.set_step_index(1)

    yaw, outcome = _plan_and_run(search)
    search._record_result(yaw, 0.004, outcome)

    assert search.result_method == "serial refine"
    assert search.result_angles.count("T") == 3
    assert search.result_gain_positive


def test_the_progress_bar_stays_within_its_track(search: SearchState) -> None:
    search.progress = 0.5
    assert search.progress_percent == "50.0%"

    search.progress = 1.7
    assert search.progress_percent == "100.0%"

    search.progress = -0.2
    assert search.progress_percent == "0.0%"


def test_the_bound_warning_names_the_limit_it_hit(search: SearchState) -> None:
    assert "±30°" in search.bound_warning
    assert "not a plainly optimal answer" in search.bound_warning
