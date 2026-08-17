"""The advisor panel: six states, and the scorecard that gives the project its answer.

The panel runs the real ``GroqYawAdvisor``; only the model behind it is scripted,
via Pydantic AI's ``FunctionModel``. So these tests exercise the same prompt, the
same output validation and the same retry path the live workbench does, with no
key and no network.

The elapsed counter is not tested -- it is a sleep and a subtraction inside a
background task. What is tested is every state the panel can be in, and the
scorecard arithmetic, because that number is the research result.
"""

from __future__ import annotations

import pytest

from agentic_wind_farm.infrastructure.groq_advisor import GroqAdvisorError
from agentic_wind_farm.interface.web import engine
from agentic_wind_farm.interface.web.engine import HAS_GROQ_CREDENTIALS
from agentic_wind_farm.interface.web.state import (
    AdvisorState,
    SearchState,
    WorkbenchState,
    unavailable_advisor_message,
)


def _ask(advisor: AdvisorState, *, corrected: bool = False, round_trip: float = 3.2):
    """Do what the background handler does once the model has answered."""
    plan = advisor._advisor_plan()
    assert plan is not None
    recommendation = plan["recommend"]()
    advisor._record_recommendation(
        recommendation, round_trip, corrected or plan["corrected"].is_set()
    )


def _run_reference(search: SearchState) -> None:
    plan = search._search_plan()
    assert plan is not None
    outcome = list(plan["exhaustive"]())[-1].outcome
    assert outcome is not None
    search._record_result(outcome.yaw, 0.05, outcome)


# --------------------------------------------------------------------------
# States
# --------------------------------------------------------------------------


def test_it_starts_idle_and_invites_a_question(advisor: AdvisorState) -> None:
    assert advisor.advisor_stage == "idle"
    assert advisor.ask_label == "Ask the advisor"
    assert not advisor.is_busy
    assert not advisor.has_recommendation
    assert not advisor.has_failed


def test_the_panel_names_the_model_that_will_answer(advisor: AdvisorState) -> None:
    """A real model answers now, so the panel names it rather than a stand-in.

    Asserted by delegation: the configured model is environment-dependent, and
    that the panel follows the configuration is what holds on every machine.
    """
    assert advisor.model_name == engine.ADVISOR_NAME
    assert "simulated" not in advisor.model_name


def test_a_second_question_offers_to_ask_again(
    workbench: WorkbenchState, advisor: AdvisorState
) -> None:
    workbench.step_index = 1
    _ask(advisor)

    assert advisor.has_recommendation
    assert advisor.ask_label == "Ask again"


def test_without_an_advisor_the_control_is_hidden_entirely(
    monkeypatch, advisor: AdvisorState
) -> None:
    """A button that cannot work is worse than no button.

    With no key there is no advisor, and the panel offers nothing to press rather
    than failing on the press.
    """
    monkeypatch.setattr(engine, "advisor", None)

    assert advisor.is_unavailable
    assert advisor._advisor_plan() is None


def test_with_no_key_the_message_says_how_to_get_one() -> None:
    assert "console.groq.com/keys" in unavailable_advisor_message(has_credentials=False)


def test_with_a_key_present_the_message_blames_the_configuration() -> None:
    """Because the key is not what is missing.

    Telling someone who has a key that they need a key would send them looking for
    a problem that is not there.
    """
    message = unavailable_advisor_message(has_credentials=True)

    assert "GROQ_MODEL" in message
    assert "console.groq.com" not in message


def test_the_panel_reports_whichever_situation_this_machine_is_in(
    monkeypatch, advisor: AdvisorState
) -> None:
    """Asserted by delegation rather than by content.

    An earlier version of this test asserted the "a key is present" wording, which
    passed on a development machine with a configured key and failed in CI, where
    there is none. The wording is env-dependent by design; that it follows the
    environment is what can actually be checked everywhere.
    """
    monkeypatch.setattr(engine, "advisor", None)

    assert advisor.unavailable_detail == unavailable_advisor_message(
        HAS_GROQ_CREDENTIALS
    )


def test_the_thinking_stage_explains_a_correction(advisor: AdvisorState) -> None:
    """A retry is the guard that stops an out-of-range angle reaching the farm,
    so it is shown rather than hidden."""
    advisor.advisor_stage = "correcting"

    assert advisor.is_busy
    assert advisor.is_correcting
    assert advisor.stage_text == "Correcting an inadmissible angle"
    assert "doubles the round trip" in advisor.correction_note


def test_the_waiting_stage_says_what_it_is_waiting_for(advisor: AdvisorState) -> None:
    advisor.advisor_stage = "thinking"

    assert advisor.is_busy
    assert not advisor.is_correcting
    assert advisor.stage_text == "Waiting on the model"


def test_the_elapsed_counter_is_shown_to_a_tenth(advisor: AdvisorState) -> None:
    advisor.elapsed_s = 2.34

    assert advisor.elapsed_label == "2.3 s"


# --------------------------------------------------------------------------
# A recommendation
# --------------------------------------------------------------------------


def test_a_recommendation_reports_measured_figures(
    workbench: WorkbenchState, advisor: AdvisorState
) -> None:
    """The design's documented LLM case: +25 degrees for 2.173 MW."""
    workbench.step_index = 1

    _ask(advisor)

    assert advisor.result_angles == "T0 +25.0°"
    assert advisor.result_power == "2.173 MW"
    assert advisor.result_gain == "+3.01%"
    assert advisor.result_gain_positive
    assert advisor.result_round_trip == "3.20 s"


def test_the_models_claim_is_shown_as_a_claim(
    workbench: WorkbenchState, advisor: AdvisorState
) -> None:
    """A model's confidence in its answer is not evidence about the answer.

    Collapsing the two would launder an assertion into a result, so the panel
    prints both and says which is which. The model claimed 5.2 per cent; the wake
    model measured 3.01, and both are on screen.
    """
    workbench.step_index = 1
    _ask(advisor)

    assert advisor.has_claim
    assert advisor.result_claim == "+5.2%"
    assert advisor.result_gain == "+3.01%"
    assert "not measured" in advisor.claim_note
    assert "from the wake model" in advisor.claim_note


def test_a_model_that_claims_nothing_is_not_given_words(
    workbench: WorkbenchState,
    advisor: AdvisorState,
    install_advisor,
    proposal,
) -> None:
    """Absent is not zero, and the panel drops the row rather than inventing one."""
    install_advisor(proposal([25.0, 0.0]))
    workbench.step_index = 1

    _ask(advisor)

    assert not advisor.has_claim
    assert advisor.result_claim == ""


def test_a_corrected_round_trip_says_so(
    workbench: WorkbenchState, advisor: AdvisorState
) -> None:
    workbench.step_index = 1

    _ask(advisor, corrected=True, round_trip=5.4)

    assert advisor.result_round_trip == "5.40 s (incl. correction)"


def test_an_inadmissible_angle_is_corrected_and_reported_as_such(
    workbench: WorkbenchState,
    advisor: AdvisorState,
    install_advisor,
    proposal,
) -> None:
    """The correcting stage is a real retry, not a timer.

    The model proposes 85 degrees, the output validator refuses it, and the panel
    learns about the correction while it is happening -- then says the round trip
    included one.
    """
    install_advisor(proposal([85.0, 0.0]), proposal([25.0, 0.0]))
    workbench.step_index = 1

    plan = advisor._advisor_plan()
    assert plan is not None
    assert not plan["corrected"].is_set(), "nothing to report before the call"

    recommendation = plan["recommend"]()

    assert plan["corrected"].is_set()
    assert recommendation.yaw.angles == (25.0, 0.0)

    advisor._record_recommendation(recommendation, 5.4, plan["corrected"].is_set())
    assert advisor.result_round_trip == "5.40 s (incl. correction)"
    assert advisor.result_corrected


def test_a_model_that_never_answers_admissibly_fails_the_panel(
    workbench: WorkbenchState,
    advisor: AdvisorState,
    install_advisor,
    proposal,
) -> None:
    """The failure path is the advisor's own exception, reaching the handler."""
    install_advisor(proposal([85.0, 0.0]), proposal([90.0, 0.0]))
    workbench.step_index = 1

    plan = advisor._advisor_plan()
    assert plan is not None

    with pytest.raises(GroqAdvisorError):
        plan["recommend"]()


def test_applying_the_recommendation_moves_the_farm_onto_it(
    workbench: WorkbenchState, advisor: AdvisorState
) -> None:
    workbench.step_index = 1
    _ask(advisor)

    advisor.apply_recommendation()

    assert workbench.turbines[0].yaw == pytest.approx(25.0)
    assert workbench._snapshot.gain_percent == pytest.approx(3.01, abs=0.02)


def test_applying_a_recommendation_drags_the_sliders_along(
    workbench: WorkbenchState, advisor: AdvisorState
) -> None:
    workbench.step_index = 1
    _ask(advisor)
    before = workbench.control_epoch

    advisor.apply_recommendation()

    assert workbench.control_epoch > before


def test_applying_nothing_does_nothing(
    workbench: WorkbenchState, advisor: AdvisorState
) -> None:
    advisor.apply_recommendation()

    assert workbench.turbines[0].yaw == 0.0


def test_a_farm_with_no_adjustable_turbines_has_nothing_to_ask(
    search: SearchState, advisor: AdvisorState
) -> None:
    search.adjust_none()

    assert advisor._advisor_plan() is None


# --------------------------------------------------------------------------
# The scorecard
# --------------------------------------------------------------------------


def test_there_is_no_scorecard_without_a_reference(
    workbench: WorkbenchState, advisor: AdvisorState
) -> None:
    """A recommendation on its own is not a result. The panel says what to do."""
    workbench.step_index = 1
    _ask(advisor)

    assert not advisor.has_scorecard
    assert "Run the exhaustive optimum" in advisor.no_scorecard_note


def test_the_scorecard_measures_the_shortfall(
    workbench: WorkbenchState, search: SearchState, advisor: AdvisorState
) -> None:
    """+3.01 against an available +3.37 is 89.4 per cent captured, 5 degrees out.

    This number is the research answer the whole instrument is built to produce.
    """
    workbench.step_index = 1
    _ask(advisor)
    _run_reference(search)

    assert advisor.has_scorecard
    assert advisor.captured_label == "89.4%"
    assert advisor.captured_bar_width == "89.4%"
    assert advisor.angle_error_label == "5.0°"
    assert advisor.beat_baseline_label == "yes"
    assert advisor.beat_baseline_colour == "var(--stat-good)"


def test_the_scorecard_colour_grades_the_shortfall(
    workbench: WorkbenchState, search: SearchState, advisor: AdvisorState
) -> None:
    """Near-complete capture is good, half is a warning, worse is a failure."""
    workbench.step_index = 1
    _ask(advisor)
    _run_reference(search)

    assert advisor.captured_colour == "var(--stat-warn)"

    advisor.advisor_gain_percent = 3.36  # almost all of the available gain
    assert advisor.captured_colour == "var(--stat-good)"

    advisor.advisor_gain_percent = 0.5
    assert advisor.captured_colour == "var(--stat-crit)"


def test_the_scorecard_names_the_reference_it_used(
    workbench: WorkbenchState, search: SearchState, advisor: AdvisorState
) -> None:
    """Capturing 90 per cent of a near-optimal reference is a weaker claim than
    capturing 90 per cent of the exact optimum, so the label follows the
    measurement rather than the currently-selected toggle."""
    workbench.step_index = 1
    _ask(advisor)
    _run_reference(search)
    assert advisor.scorecard_reference == "exhaustive"

    search.choose_method("serial")

    # The reference was cleared with the method change, so no stale claim survives.
    assert not advisor.has_scorecard


def test_changing_the_search_setup_invalidates_the_scorecard(
    workbench: WorkbenchState, search: SearchState, advisor: AdvisorState
) -> None:
    """Both sides have to describe the same farm at the same operating point."""
    workbench.step_index = 1
    _ask(advisor)
    _run_reference(search)
    assert advisor.has_scorecard

    search.toggle_adjustable(1)

    assert not advisor.has_scorecard


def test_an_advisor_that_loses_power_is_marked_as_not_beating_the_baseline(
    advisor: AdvisorState,
) -> None:
    advisor.advisor_gain_percent = -1.2

    assert advisor.beat_baseline_label == "no"
    assert advisor.beat_baseline_colour == "var(--stat-crit)"


def test_capturing_nothing_available_counts_as_a_full_pass(
    workbench: WorkbenchState,
    search: SearchState,
    advisor: AdvisorState,
    install_advisor,
    proposal,
) -> None:
    """Side on to the flow there is no gain to capture, so leaving the rotors
    alone is the right answer and should not score as a failure."""
    install_advisor(proposal([0.0, 0.0], target_turbines=[]))
    workbench.load_layout([(0.0, 0.0), (0.0, 500.0)], [0])
    workbench.step_index = 1
    _ask(advisor)
    _run_reference(search)

    assert advisor.has_scorecard
    assert advisor.captured_label == "100.0%"


def test_the_bar_cannot_overflow_its_track(
    workbench: WorkbenchState, search: SearchState, advisor: AdvisorState
) -> None:
    """Serial refine is near-optimal, so an advisor can occasionally beat it and
    capture more than 100 per cent. The number is honest; the bar is clamped."""
    workbench.step_index = 1
    _ask(advisor)
    _run_reference(search)

    advisor.advisor_gain_percent = 6.0  # well past the reference

    assert advisor.captured_bar_width == "100.0%"
    assert float(advisor.captured_label.rstrip("%")) > 100.0
