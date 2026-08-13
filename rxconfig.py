"""Reflex configuration for the Wake Control Workbench.

This module must not import the app module. Reflex reads the config while
resolving ``app_module_import``, and defining a State class mid-import breaks
``get_config()``.

``app_module_import`` is what lets the app live inside the ``src`` layout at
``agentic_wind_farm.interface.web.app`` instead of the flat ``<app_name>/``
directory Reflex assumes by default.
"""

import reflex as rx

config = rx.Config(
    app_name="wake_workbench",
    app_module_import="agentic_wind_farm.interface.web.app",
    # The design supplies every colour itself through CSS custom properties, so
    # no Radix theme is installed. "system" means the built-in ThemeProvider
    # resolves the initial mode from prefers-color-scheme.
    default_color_mode="system",
    # Pinned rather than left to find the next free port, so the URL is the same
    # every time. In dev mode Reflex will still move if the port is taken, which
    # usually means a previous run is still alive.
    frontend_port=3000,
    backend_port=8000,
)
