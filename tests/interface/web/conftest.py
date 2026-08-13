"""Building Reflex state instances outside a running app.

Two things make this less obvious than it looks, both found by trying it:

``WorkbenchState()`` raises ``ReflexRuntimeError`` -- Reflex refuses direct
instantiation to stop app code doing it by accident -- so the internal flag is
required.

A substate cannot be built on its own either. Cross-state invalidation walks the
tree from the real ``rx.State`` root looking for the state that *defines* a
computed var, so a substate constructed in isolation raises as soon as anything
writes an inherited var. The tree has to be built from the root and navigated
into.
"""

from __future__ import annotations

import pytest
import reflex as rx

from agentic_wind_farm.interface.web.state import (
    AdvisorState,
    CanvasState,
    ConditionsState,
    CurveState,
    HistoryState,
    SearchState,
    SelectionState,
    SummaryState,
    SweepState,
    TableState,
    WorkbenchState,
)


def substate_of[StateT: rx.State](root: rx.State, state_class: type[StateT]) -> StateT:
    """Navigate to ``state_class`` within an existing state tree.

    Every panel in the workbench shares one root, so tests that touch two panels
    must reach both through the *same* root -- otherwise a write on one is
    invisible to the other and the test proves nothing.
    """
    path = tuple(state_class.get_full_name().split("."))[1:]
    return root.get_substate(path)  # type: ignore[return-value]


@pytest.fixture
def root() -> rx.State:
    """A fresh state tree per test."""
    return rx.State(_reflex_internal_init=True)


@pytest.fixture
def workbench(root: rx.State) -> WorkbenchState:
    return substate_of(root, WorkbenchState)


@pytest.fixture
def summary(root: rx.State) -> SummaryState:
    return substate_of(root, SummaryState)


@pytest.fixture
def table(root: rx.State) -> TableState:
    return substate_of(root, TableState)


@pytest.fixture
def conditions_panel(root: rx.State) -> ConditionsState:
    return substate_of(root, ConditionsState)


@pytest.fixture
def selection(root: rx.State) -> SelectionState:
    return substate_of(root, SelectionState)


@pytest.fixture
def canvas(root: rx.State) -> CanvasState:
    return substate_of(root, CanvasState)


@pytest.fixture
def curve(root: rx.State) -> CurveState:
    return substate_of(root, CurveState)


@pytest.fixture
def search(root: rx.State) -> SearchState:
    return substate_of(root, SearchState)


@pytest.fixture
def advisor(root: rx.State) -> AdvisorState:
    return substate_of(root, AdvisorState)


@pytest.fixture
def history(root: rx.State) -> HistoryState:
    return substate_of(root, HistoryState)


@pytest.fixture
def sweep(root: rx.State) -> SweepState:
    return substate_of(root, SweepState)
