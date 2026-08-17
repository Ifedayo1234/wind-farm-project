"""Telemetry configuration, without configuring any telemetry.

``logfire.configure`` mutates process-global state and opens an exporter, so
these tests capture the call rather than making it. What is worth checking is the
contract this module holds to: that no token means nothing is sent, that the
agent is instrumented, and that a second call does not tear down a live exporter.

The last test here checks the boundary the whole design rests on -- that the test
suite itself is never instrumented.
"""

from __future__ import annotations

import pytest
from pydantic_ai import Agent

from agentic_wind_farm.infrastructure import telemetry
from agentic_wind_farm.infrastructure.config import Settings


@pytest.fixture
def captured(monkeypatch) -> dict:
    """Intercept the Logfire calls and let each test start unconfigured."""
    calls: dict = {"configure": None, "instrumented": 0}

    def configure(**kwargs):
        calls["configure"] = kwargs

    def instrument_pydantic_ai(*args, **kwargs):
        calls["instrumented"] += 1

    monkeypatch.setattr(telemetry.logfire, "configure", configure)
    monkeypatch.setattr(
        telemetry.logfire, "instrument_pydantic_ai", instrument_pydantic_ai
    )
    monkeypatch.setattr(telemetry, "_configured", False)
    return calls


def _settings(**overrides) -> Settings:
    return Settings(**({"groq_api_key": "test-key"} | overrides))


# --------------------------------------------------------------------------
# Whether anything is sent
# --------------------------------------------------------------------------


def test_without_a_token_the_instrumentation_is_inert(captured) -> None:
    """Nothing about the app is gated on Logfire, so nothing may break without it."""
    sending = telemetry.configure_telemetry(_settings(logfire_token=""))

    assert sending is False
    assert captured["configure"]["send_to_logfire"] == "if-token-present"
    assert captured["configure"]["token"] is None


def test_an_empty_token_defers_to_the_environment(captured) -> None:
    """``None`` rather than ``""``, so Logfire still reads LOGFIRE_TOKEN itself.

    That is how CI and a deployment supply it, and passing an empty string would
    override the environment with nothing.
    """
    telemetry.configure_telemetry(_settings(logfire_token="   "))

    assert captured["configure"]["token"] is None


def test_with_a_token_telemetry_is_live(captured) -> None:
    sending = telemetry.configure_telemetry(_settings(logfire_token="write-token"))

    assert sending is True
    assert captured["configure"]["token"] == "write-token"


def test_a_token_makes_the_settings_report_credentials() -> None:
    assert _settings(logfire_token="write-token").has_logfire_credentials
    assert not _settings(logfire_token="").has_logfire_credentials
    assert not _settings(logfire_token="  ").has_logfire_credentials


# --------------------------------------------------------------------------
# What is configured
# --------------------------------------------------------------------------


def test_the_agent_is_instrumented(captured) -> None:
    """The point of the module. Instrumenting is global, not per agent."""
    telemetry.configure_telemetry(_settings())

    assert captured["instrumented"] == 1


def test_the_service_is_named_and_versioned(captured) -> None:
    """So a trace can be attributed to a release rather than to a laptop."""
    telemetry.configure_telemetry(_settings())

    assert captured["configure"]["service_name"] == telemetry.SERVICE_NAME
    assert captured["configure"]["service_version"] == telemetry._service_version()


def test_the_environment_is_carried_through(captured) -> None:
    telemetry.configure_telemetry(_settings(logfire_environment="staging"))

    assert captured["configure"]["environment"] == "staging"


def test_the_console_stays_quiet_unless_it_is_asked_for(captured) -> None:
    """Traces would otherwise interleave with the CLI's own output."""
    telemetry.configure_telemetry(_settings())

    assert captured["configure"]["console"] is False


def test_asking_for_console_output_lets_logfire_choose_the_format(captured) -> None:
    """``None`` means Logfire's own defaults, not "off"."""
    telemetry.configure_telemetry(_settings(logfire_console=True))

    assert captured["configure"]["console"] is None


# --------------------------------------------------------------------------
# Calling it more than once
# --------------------------------------------------------------------------


def test_configuring_twice_configures_once(captured) -> None:
    """Both entry points may be reached in one process.

    Reconfiguring would tear down a live exporter, so the second call reports the
    state and does nothing else.
    """
    first = telemetry.configure_telemetry(_settings(logfire_token="write-token"))
    captured["configure"] = None

    second = telemetry.configure_telemetry(_settings(logfire_token="write-token"))

    assert first is second is True
    assert captured["configure"] is None, "reconfigured a live exporter"
    assert captured["instrumented"] == 1


# --------------------------------------------------------------------------
# The boundary
# --------------------------------------------------------------------------


def test_the_test_suite_is_never_instrumented() -> None:
    """No fixture run should reach a developer's dashboard.

    Only the entry points configure telemetry -- ``interface.cli.main`` and the
    Reflex ``app`` module -- and no test imports either. If this fails, something
    started configuring Logfire on import, and every scripted ``FunctionModel``
    run in this suite is now being exported as a real agent trace.
    """
    assert Agent._instrument_default is False
