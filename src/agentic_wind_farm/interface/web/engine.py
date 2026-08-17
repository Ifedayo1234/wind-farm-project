"""The simulator and advisor the interface runs against.

This is the seam. The workbench talks only to the ``WakeSimulator`` and
``YawAdvisor`` protocols, so the line below is the entire difference between the
responsive stand-in and the reference solver:

    _SIMULATOR: WakeSimulator = FlorisWakeSimulator()

FLORIS is not wired in yet because it costs roughly a second per evaluation
batch, which no slider can absorb. See ``AnalyticWakeSimulator`` for how far the
stand-in can be trusted -- exact at the calibration point, and up to ten per cent
out away from it.

Constructed once at module scope rather than per request: the simulator is
stateless apart from an internal cache, and rebuilding it per event would throw
that away.
"""

from __future__ import annotations

from agentic_wind_farm.application.selection import best_candidate
from agentic_wind_farm.domain.constraints import YawConstraints
from agentic_wind_farm.domain.ports import WakeSimulator
from agentic_wind_farm.infrastructure.analytic_simulator import (
    ROTOR_DIAMETER_M,
    AnalyticWakeSimulator,
)
from agentic_wind_farm.infrastructure.config import (
    MissingCredentialsError,
    get_settings,
)
from agentic_wind_farm.infrastructure.groq_advisor import GroqYawAdvisor

simulator: WakeSimulator = AnalyticWakeSimulator()

HAS_GROQ_CREDENTIALS: bool = get_settings().has_groq_credentials
"""Whether a Groq key is configured, read once when this module is imported.

Read here rather than inside a computed var. Settings are fixed for the life of
the process, and a *cached* var reaching for a global singleton would depend on
something Reflex's dependency tracker cannot see -- so it would never invalidate
if that ever stopped being true. Reading it once, in the module that already holds
the process-lifetime configuration, makes the dependency explicit.
"""

DEFAULT_CONSTRAINTS = YawConstraints(min_deg=-30.0, max_deg=30.0, step_deg=1.0)


def _build_advisor() -> GroqYawAdvisor | None:
    """The real advisor, or nothing at all.

    The workbench runs the live model or says so. There is a stand-in advisor in
    the infrastructure layer, but quietly substituting it here would put invented
    figures under a panel headed with a real model name -- and the panel exists
    precisely to separate what a model claims from what the wake model measures.

    ``None`` is therefore the single source of truth for "unavailable": no key,
    or a key that could not be turned into a client.
    """
    if not HAS_GROQ_CREDENTIALS:
        return None
    try:
        return GroqYawAdvisor(constraints=DEFAULT_CONSTRAINTS)
    except MissingCredentialsError:
        return None


advisor: GroqYawAdvisor | None = _build_advisor()
"""The live advisor, built once at import, or ``None`` if it could not be.

Constructed at module scope for the same reason the simulator is: it holds an
HTTP client, and rebuilding it per question would open a new connection for every
click. It carries no state between runs -- everything run-scoped travels in the
agent's dependencies -- so one instance serves every session.

Read through the module (``engine.advisor``) rather than imported by name, so a
test can substitute a scripted model for it.
"""

ADVISOR_NAME: str = get_settings().groq_model
"""The configured model, named even when the advisor could not be built.

A panel that cannot say which model is missing is less useful than one that can.
"""

# Also exposed with its concrete type, for the two call sites that need the
# richer results the protocol does not promise: the per-turbine wake-only loss,
# and the bare power grid the exhaustive search runs on.
analytic = simulator
assert isinstance(analytic, AnalyticWakeSimulator)

MAX_TURBINES = 16
"""The design's stated ceiling. Beyond this the canvas labels collide."""

SEARCH_CANDIDATE_CEILING = 226_981
"""Exactly 61 cubed: three adjustable turbines at a one-degree step.

The application layer's ``DEFAULT_MAX_CANDIDATES`` is 5,000, which the UI
specification flags as mis-set. That default is left alone -- correcting it for
the FLORIS path is a separate change with different constraints -- and the web
layer passes this value instead.
"""

ROTOR_DIAMETER = ROTOR_DIAMETER_M
"""One rotor diameter in metres, the unit the canvas and table measure in."""

# Re-exported so the panels have one place to import their policy from. Defined in
# the application layer because the searchers need it too, and this module is
# interface-side -- they cannot reach in here.
__all__ = [
    "ADVISOR_NAME",
    "DEFAULT_CONSTRAINTS",
    "HAS_GROQ_CREDENTIALS",
    "MAX_TURBINES",
    "ROTOR_DIAMETER",
    "SEARCH_CANDIDATE_CEILING",
    "advisor",
    "analytic",
    "best_candidate",
    "simulator",
]
