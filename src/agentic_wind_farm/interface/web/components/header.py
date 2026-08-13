"""The sticky header: identity, the two screens, and the conditions readout.

The conditions summary sits up here rather than only in the left rail because
every number below it is conditional on those three values. A figure read off the
table without knowing the wind speed it belongs to is not a result.
"""

from __future__ import annotations

import reflex as rx

from agentic_wind_farm.interface.web import tokens as tk
from agentic_wind_farm.interface.web.components.ui import mono
from agentic_wind_farm.interface.web.state import WorkbenchState

_TAB_STYLE = {
    "border": "none",
    "borderRadius": "3px",
    "padding": "4px 12px",
    "fontFamily": tk.FONT_DISPLAY,
    "fontSize": "12px",
    "fontWeight": "600",
    "textDecoration": "none",
}


def _tab(label: str, route: str, active: bool) -> rx.Component:
    return rx.el.a(
        label,
        href=route,
        style={
            **_TAB_STYLE,
            "background": tk.SURFACE if active else "transparent",
            "color": tk.INK if active else tk.INK_3,
        },
    )


def header(active_route: str = "/") -> rx.Component:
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
        rx.el.div(
            _tab("Workbench", "/", active_route == "/"),
            _tab("Sweep", "/sweep", active_route == "/sweep"),
            style={
                "display": "flex",
                "gap": "2px",
                "background": tk.SURFACE_2,
                "border": f"1px solid {tk.RULE}",
                "borderRadius": "4px",
                "padding": "2px",
            },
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
