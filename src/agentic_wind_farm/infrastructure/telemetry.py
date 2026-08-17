"""Observability for the LLM advisor, via Logfire.

An advisor is the one part of this system whose behaviour cannot be read off its
own source. The wake model is deterministic and its numbers are reproducible from
the inputs; the model is neither. What it was actually asked, what it proposed,
how long the round trip took, how many tokens it cost, and how often the output
validator sent it back are facts that exist only at run time -- and they are
precisely the facts the project's question turns on.

Logfire is Pydantic's OpenTelemetry backend, and Pydantic AI emits GenAI
semantic-convention spans into it directly. ``instrument_pydantic_ai`` is a
global switch rather than a per-agent one, so this module is called once from a
composition root and every agent in the process is covered.

Two deliberate boundaries:

**Nothing is configured on import.** Only :func:`configure_telemetry` touches
global state, and only the entry points call it -- ``interface.cli.main`` and the
Reflex ``app`` module. The test suite imports neither, so a scripted
``FunctionModel`` run never emits a span and a developer's dashboard never fills
up with fixtures. This is the same discipline that keeps the tests off the Groq
API.

**No token, no telemetry.** ``send_to_logfire="if-token-present"`` makes the whole
thing inert without ``LOGFIRE_TOKEN``, so the workbench and the CLI behave
identically for someone who has never heard of Logfire.
"""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version

import logfire

from agentic_wind_farm.infrastructure.config import Settings, get_settings

SERVICE_NAME = "agentic-wind-farm"

_configured = False


def _service_version() -> str | None:
    """The installed package version, so a trace can be tied to a release."""
    try:
        return version("wind-farm-project")
    except PackageNotFoundError:
        return None


def configure_telemetry(settings: Settings | None = None) -> bool:
    """Configure Logfire and instrument every Pydantic AI agent in this process.

    Idempotent: calling it twice is a no-op, because both entry points may be
    reached in one process and reconfiguring would tear down a live exporter.

    Prompts and completions are included. They are the whole point here -- a span
    that records only that a model was called, and not what it was asked or what
    it said, cannot answer the question this project exists to ask. Nothing in the
    prompt is sensitive: it is a farm's positions, a wind speed, and a table of
    wake losses. Logfire's default scrubbing is left on regardless.

    Args:
        settings: configuration to read the token and environment from.

    Returns:
        Whether telemetry is actually being sent. ``False`` means no token was
        configured and the instrumentation is inert -- not that anything failed.
    """
    global _configured

    settings = settings or get_settings()
    if _configured:
        return settings.has_logfire_credentials

    token = settings.logfire_token.get_secret_value().strip()
    logfire.configure(
        # An empty token is passed as None so that Logfire still falls back to
        # LOGFIRE_TOKEN in the environment, which is how CI and a deployment
        # would normally supply it.
        token=token or None,
        service_name=SERVICE_NAME,
        service_version=_service_version(),
        environment=settings.logfire_environment,
        send_to_logfire="if-token-present",
        # Spans go to the terminal only when asked for. It is the one way to read
        # an agent trace without an account, but it interleaves with the CLI's
        # own output and with the Reflex dev server's logs, so it is opt-in.
        console=None if settings.logfire_console else False,
    )
    logfire.instrument_pydantic_ai()

    _configured = True
    return settings.has_logfire_credentials
