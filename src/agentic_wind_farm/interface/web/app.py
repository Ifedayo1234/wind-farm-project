"""The Reflex application.

No Radix theme is installed: the design supplies every colour, border and font
through the custom properties in ``assets/wcw.css``, and a theme would bring its
own scale to argue with them. Light and dark are driven by Reflex's built-in
colour mode, which toggles a class on the document element and already handles
``prefers-color-scheme``, persistence and the pre-hydration flash.
"""

from __future__ import annotations

import reflex as rx

from agentic_wind_farm.infrastructure.telemetry import configure_telemetry
from agentic_wind_farm.interface.web.pages.workbench import workbench

# The app's entry point, and the only place the web surface configures telemetry.
# Nothing else imports this module, which is what keeps the test suite out of the
# instrumentation entirely. Import order does not matter: an agent resolves the
# global instrument setting on each run, not when it is constructed, so the
# advisor built during the page imports above is still covered.
configure_telemetry()

app = rx.App(stylesheets=["/wcw.css"])
app.add_page(workbench, route="/", title="Wake Control Workbench")
