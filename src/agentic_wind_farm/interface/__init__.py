"""Interface layer: the command line entry point and plotting.

``main`` is resolved lazily. Importing it pulls in the composition root, and so
transitively FLORIS, pydantic-ai and matplotlib -- measured at over a second.
Because importing a submodule executes its parent packages, an eager re-export
here made ``import agentic_wind_farm.interface.web.app`` pay for the solver and
the plotting stack before the Reflex app had done anything, on every hot reload.
"""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # pragma: no cover - for type checkers and IDEs only
    from agentic_wind_farm.interface.cli import main

_EXPORTS: dict[str, str] = {"main": "cli"}

__all__ = ["main"]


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
