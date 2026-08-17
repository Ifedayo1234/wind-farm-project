"""The sticky header: identity and the conditions readout.

The conditions summary sits up here rather than only in the left rail because
every number below it is conditional on those three values. A figure read off the
table without knowing the wind speed it belongs to is not a result.

There is one screen, so there is no navigation. The tab strip that used to select
between the workbench and the sweep went with the sweep: a tab bar offering a
single destination is furniture, not a control.
"""

from __future__ import annotations

import reflex as rx

from agentic_wind_farm.interface.web import tokens as tk
from agentic_wind_farm.interface.web.components.ui import mono
from agentic_wind_farm.interface.web.state import WorkbenchState


def header() -> rx.Component:
    return rx.el.div(
        rx.el.div(
            rx.el.span(
                "Wake Control Workbench",
                style={
                    "fontFamily": tk.FONT_DISPLAY,
                    "fontWeight": "700",
                    "fontSize": "14.5px",
                    "letterSpacing": "-.02em",
                },
            ),
            mono("v1 prototype", "10px", tk.INK_3, letterSpacing=".12em", textTransform="uppercase"),
            style={"display": "flex", "alignItems": "baseline", "gap": "10px"},
        ),
        rx.el.div(style={"flex": "1"}),
        mono(WorkbenchState.conditions_summary, "11px", tk.INK_3),
        rx.el.button(
            "theme",
            on_click=rx.toggle_color_mode,
            title="Toggle light / dark",
            style={
                "border": f"1px solid {tk.RULE}",
                "background": tk.SURFACE_2,
                "color": tk.INK_2,
                "borderRadius": "4px",
                "padding": "4px 10px",
                "fontFamily": tk.FONT_MONO,
                "fontSize": "11px",
                "letterSpacing": ".06em",
                "textTransform": "uppercase",
            },
        ),
        style={
            "position": "sticky",
            "top": "0",
            "zIndex": "30",
            "display": "flex",
            "alignItems": "center",
            "gap": "18px",
            "padding": "0 16px",
            "height": "50px",
            "background": tk.SURFACE,
            "borderBottom": f"1px solid {tk.RULE}",
        },
    )
