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

A third thing, found the same way: the advisor panel now runs the real
``GroqYawAdvisor``, so any test that asks it a question would make a live API
call on a machine with a key configured -- slow, billable, and nondeterministic.
``live_advisor`` below is autouse for the whole web suite so that never happens.
"""

from __future__ import annotations

import pytest
import reflex as rx

from agentic_wind_farm.infrastructure.config import Settings
from agentic_wind_farm.infrastructure.groq_advisor import GroqYawAdvisor
from agentic_wind_farm.interface.web import engine
from agentic_wind_farm.interface.web.engine import DEFAULT_CONSTRAINTS
from agentic_wind_farm.interface.web.state import (
    AdvisorState,
    CanvasState,
    ConditionsState,
    CurveState,
    HistoryState,
    SearchState,
    SelectionState,
    SummaryState,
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
def install_advisor(monkeypatch, scripted_model):
    """Point the workbench's advisor seam at a scripted model.

    The seam is read as ``engine.advisor`` rather than imported by name precisely
    so this is possible: the panel gets the genuine advisor -- same prompt, same
    output validation, same retry path -- and the test decides what the model says.
    """

    def install(*proposals: dict) -> GroqYawAdvisor:
        advisor = GroqYawAdvisor(
            model=scripted_model(*proposals),
            settings=Settings(groq_api_key="test-key", groq_max_retries=1),
            constraints=DEFAULT_CONSTRAINTS,
        )
        monkeypatch.setattr(engine, "advisor", advisor)
        return advisor

    return install


@pytest.fixture(autouse=True)
def live_advisor(install_advisor, proposal):
    """The default answer: the design's documented case, +25 degrees on T0.

    Autouse, so no test can reach the network by forgetting to ask for it.
    """
    return install_advisor(proposal([25.0, 0.0], expected_gain_percent=5.2))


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
