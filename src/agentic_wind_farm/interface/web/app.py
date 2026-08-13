"""The Reflex application.

No Radix theme is installed: the design supplies every colour, border and font
through the custom properties in ``assets/wcw.css``, and a theme would bring its
own scale to argue with them. Light and dark are driven by Reflex's built-in
colour mode, which toggles a class on the document element and already handles
``prefers-color-scheme``, persistence and the pre-hydration flash.
"""

from __future__ import annotations

import reflex as rx

from agentic_wind_farm.interface.web.pages.sweep import sweep
from agentic_wind_farm.interface.web.pages.workbench import workbench

app = rx.App(stylesheets=["/wcw.css"])
app.add_page(workbench, route="/", title="Wake Control Workbench")
app.add_page(sweep, route="/sweep", title="Wake Control Workbench — Sweep")
