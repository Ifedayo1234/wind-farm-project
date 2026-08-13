"""Kept runs, and the CSV that leaves the tool.

A single reading is not a result. These tests are mostly about whether a run
survives changing the wind and coming back -- because that is what turns a number
on screen into evidence.
"""

from __future__ import annotations

import base64
import re

import pytest

from agentic_wind_farm.interface.web.state import (
    AdvisorState,
    HistoryState,
    SearchState,
    WorkbenchState,
)


def _ask(advisor: AdvisorState) -> None:
    plan = advisor._advisor_plan()
    assert plan is not None
    advisor._record_recommendation(plan["recommend"](), 3.2, False)


def _run_reference(search: SearchState) -> None:
    plan = search._search_plan()
    assert plan is not None
    outcome = list(plan["exhaustive"]())[-1].outcome
    assert outcome is not None
    search._record_result(outcome.yaw, 0.05, outcome)


def _csv(history: HistoryState) -> str:
    spec = str(history.export_csv())
    match = re.search(r"base64,([A-Za-z0-9+/=]+)", spec)
    assert match, "download spec should carry base64 data"
    return base64.b64decode(match.group(1)).decode()


# --------------------------------------------------------------------------
# Keeping
# --------------------------------------------------------------------------


def test_it_starts_empty_and_says_what_keeping_a_run_is_for(
    history: HistoryState,
) -> None:
    assert not history.has_entries
    assert "comparable across conditions" in history.empty_note


def test_a_hand_set_run_is_recorded_as_manual(
    workbench: WorkbenchState, history: HistoryState
) -> None:
    """Setting angles by hand is a legitimate run and belongs in the comparison."""
    workbench.select(0)
    workbench.set_selected_yaw(15.0)

    history.keep_run()

    entry = history.entry_views[0]
    assert entry["label"] == "Run 1 · manual"
    assert entry["dot"] == "var(--ink-3)"
    assert entry["captured"] == ""


def test_an_advisor_run_records_its_scorecard(
    workbench: WorkbenchState,
    search: SearchState,
    advisor: AdvisorState,
    history: HistoryState,
) -> None:
    """The captured share is the number worth comparing later, so it is stored
    with the run rather than recomputed from a reference that has since moved."""
    workbench.step_index = 1
    _ask(advisor)
    _run_reference(search)
    advisor.apply_recommendation()

    history.keep_run()

    entry = history.entry_views[0]
    assert entry["label"] == "Run 1 · llm"
    assert entry["dot"] == "var(--series-llm)"
    assert entry["captured"] == "89.4% captured"
    assert entry["gain"] == "+3.01%"


def test_a_search_result_is_recorded_under_its_method(
    workbench: WorkbenchState, search: SearchState, history: HistoryState
) -> None:
    workbench.step_index = 1
    _run_reference(search)
    search.apply_result()

    history.keep_run()

    assert history.entry_views[0]["label"] == "Run 1 · exhaustive"
    assert history.entry_views[0]["dot"] == "var(--series-exh)"


def test_a_run_carries_the_conditions_that_produced_it(
    workbench: WorkbenchState, history: HistoryState
) -> None:
    """A gain of +3.4 per cent means nothing without the wind behind it."""
    workbench.set_wind_speed(11.0)
    workbench.set_wind_direction(285.0)

    history.keep_run()

    assert history.entry_views[0]["conditions"] == "11.0 m/s · 285.0°"


def test_the_newest_run_is_listed_first(
    workbench: WorkbenchState, history: HistoryState
) -> None:
    workbench.set_wind_speed(8.0)
    history.keep_run()
    workbench.set_wind_speed(12.0)
    history.keep_run()

    labels = [entry["label"] for entry in history.entry_views]

    assert labels == ["Run 2 · manual", "Run 1 · manual"]
    assert history.entry_views[0]["conditions"].startswith("12.0")


def test_the_list_is_bounded(workbench: WorkbenchState, history: HistoryState) -> None:
    """Enough to sweep a range by hand, bounded so the list stays scannable."""
    for speed in range(5, 60):
        workbench.set_wind_speed(float(speed) / 2.0)
        history.keep_run()

    assert len(history.entries) == 40


def test_an_empty_farm_cannot_be_kept(
    workbench: WorkbenchState, history: HistoryState
) -> None:
    workbench.turbines = []

    history.keep_run()

    assert not history.has_entries


def test_a_losing_run_is_not_coloured_as_a_gain(
    workbench: WorkbenchState, history: HistoryState
) -> None:
    """Yawing the downstream rotor costs power and recovers nothing."""
    workbench.select(1)
    workbench.set_selected_yaw(30.0)

    history.keep_run()

    assert history.entry_views[0]["gain"].startswith("−")
    assert history.entry_views[0]["gain_colour"] == "var(--ink-3)"


# --------------------------------------------------------------------------
# Restoring
# --------------------------------------------------------------------------


def test_restoring_a_run_puts_back_the_whole_operating_point(
    workbench: WorkbenchState, history: HistoryState
) -> None:
    """Layout, angles and conditions. Anything less would not be reproducible."""
    workbench.select(0)
    workbench.set_selected_yaw(20.0)
    workbench.set_wind_speed(9.5)
    workbench.set_wind_direction(300.0)
    workbench.set_turbulence(0.12)
    history.keep_run()

    workbench.set_wind_speed(14.0)
    workbench.set_wind_direction(30.0)
    workbench.reset_selected_yaw()

    history.restore(0)

    assert workbench.wind_speed == pytest.approx(9.5)
    assert workbench.wind_direction == pytest.approx(300.0)
    assert workbench.turbulence == pytest.approx(0.12)
    assert workbench.turbines[0].yaw == pytest.approx(20.0)


def test_restoring_a_run_drags_the_sliders_along(
    workbench: WorkbenchState, history: HistoryState
) -> None:
    history.keep_run()
    before = workbench.control_epoch

    history.restore(0)

    assert workbench.control_epoch > before


def test_restoring_reproduces_the_recorded_power(
    workbench: WorkbenchState, history: HistoryState
) -> None:
    """The check that makes a kept run evidence rather than a screenshot."""
    workbench.select(0)
    workbench.set_selected_yaw(25.0)
    workbench.set_wind_speed(9.0)
    history.keep_run()
    recorded = history.entries[0].power_mw

    workbench.set_wind_speed(13.0)
    workbench.reset_selected_yaw()
    history.restore(0)

    assert workbench._snapshot.farm_mw == pytest.approx(recorded, abs=1e-6)


def test_restoring_a_run_that_is_not_there_is_harmless(
    history: HistoryState,
) -> None:
    history.restore(3)

    assert not history.has_entries


def test_a_restored_run_leaves_a_valid_selection(
    workbench: WorkbenchState, history: HistoryState
) -> None:
    history.keep_run()
    workbench.load_preset("grid3")

    history.restore(0)

    assert workbench.selected is not None


# --------------------------------------------------------------------------
# Export
# --------------------------------------------------------------------------


def test_the_csv_names_its_columns(history: HistoryState) -> None:
    header = _csv(history).splitlines()[0]

    assert header.split(",") == [
        "run",
        "advisor",
        "reference",
        "wind_speed_ms",
        "wind_direction_deg",
        "turbulence_intensity",
        "turbines",
        "farm_power_mw",
        "gain_percent",
        "captured_percent",
    ]


def test_the_csv_reads_oldest_first(
    workbench: WorkbenchState, history: HistoryState
) -> None:
    """The list shows newest first; the file reads in the order things happened."""
    workbench.set_wind_speed(8.0)
    history.keep_run()
    workbench.set_wind_speed(12.0)
    history.keep_run()

    rows = _csv(history).splitlines()[1:]

    assert rows[0].startswith("1,")
    assert "8.0" in rows[0]
    assert rows[1].startswith("2,")
    assert "12.0" in rows[1]


def test_every_csv_row_is_self_describing(
    workbench: WorkbenchState,
    search: SearchState,
    advisor: AdvisorState,
    history: HistoryState,
) -> None:
    """The conditions travel with the figure, so a row can be read on its own."""
    workbench.step_index = 1
    _ask(advisor)
    _run_reference(search)
    advisor.apply_recommendation()
    history.keep_run()

    row = _csv(history).splitlines()[1].split(",")

    assert row == ["1", "llm", "exhaustive", "8.0", "270.0", "0.060", "2", "2.173", "3.01", "89.4"]


def test_a_run_without_a_scorecard_leaves_the_column_empty(
    history: HistoryState,
) -> None:
    """Empty rather than zero: no measurement is not a measurement of nothing."""
    history.keep_run()

    row = _csv(history).splitlines()[1]

    assert row.endswith(",")


def test_an_empty_history_still_exports_a_usable_file(
    history: HistoryState,
) -> None:
    """A header-only CSV opens; a zero-byte file looks like a failure."""
    content = _csv(history)

    assert content.startswith("run,advisor")
    assert content.endswith("\n")
    assert len(content.splitlines()) == 1
