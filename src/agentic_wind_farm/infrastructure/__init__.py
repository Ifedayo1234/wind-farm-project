"""Infrastructure layer: adapters onto FLORIS, Groq and the environment.

Names are resolved lazily rather than re-exported eagerly. FLORIS alone costs
around 0.8 s to import and pydantic-ai adds more, so an eager
``from .floris_simulator import FlorisWakeSimulator`` here made *any* import
below this package pay for the solver -- including callers that only wanted
``Settings``. The frontend is what cannot afford it: Reflex re-imports its app
module on every backend hot reload, and it needs no solver at all.

``interface.cli`` still pays the full cost, deliberately. It is the composition
root and imports the concrete adapters by module path, which is the point of it.

Attribute access behaves exactly as an eager re-export would --
``from agentic_wind_farm.infrastructure import Settings`` still works -- but only
the submodule that actually owns the name is imported, and only once.
"""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # pragma: no cover - for type checkers and IDEs only
    from agentic_wind_farm.infrastructure.analytic_simulator import (
        AnalyticWakeSimulator,
    )
    from agentic_wind_farm.infrastructure.config import (
        DEFAULT_FLORIS_CONFIG,
        MissingCredentialsError,
        Settings,
        get_settings,
    )
    from agentic_wind_farm.infrastructure.floris_simulator import FlorisWakeSimulator
    from agentic_wind_farm.infrastructure.groq_advisor import (
        GroqAdvisorError,
        GroqYawAdvisor,
    )
    from agentic_wind_farm.infrastructure.telemetry import configure_telemetry

_EXPORTS: dict[str, str] = {
    "AnalyticWakeSimulator": "analytic_simulator",
    "DEFAULT_FLORIS_CONFIG": "config",
    "FlorisWakeSimulator": "floris_simulator",
    "GroqAdvisorError": "groq_advisor",
    "GroqYawAdvisor": "groq_advisor",
    "MissingCredentialsError": "config",
    "Settings": "config",
    "configure_telemetry": "telemetry",
    "get_settings": "config",
}

__all__ = [
    "DEFAULT_FLORIS_CONFIG",
    "AnalyticWakeSimulator",
    "FlorisWakeSimulator",
    "GroqAdvisorError",
    "GroqYawAdvisor",
    "MissingCredentialsError",
    "Settings",
    "configure_telemetry",
    "get_settings",
]


def __getattr__(name: str) -> Any:
    """Import the submodule owning ``name`` on first access, then cache it."""
    module_name = _EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(f"{__name__}.{module_name}"), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(__all__)
