"""The sweep screen.

A narrow rail to set the sweep up, and the rest of the width for the result --
because the result is a curve across dozens of conditions and it needs the room.
"""

from __future__ import annotations

import reflex as rx

from agentic_wind_farm.interface.web import tokens as tk
from agentic_wind_farm.interface.web.components.header import header
from agentic_wind_farm.interface.web.components.sweep_chart import sweep_chart
from agentic_wind_farm.interface.web.components.sweep_panel import (
    sweep_panel,
    sweep_table,
)

_FOOTER = (
    "Every point is solved with the same wake model and the same advisors as the "
    "workbench · serial refine at a 5° yaw step is the reference at each condition."
)


def sweep() -> rx.Component:
    return rx.el.div(
        header("/sweep"),
        rx.el.div(
            sweep_panel(),
            rx.el.div(
                sweep_chart(),
                sweep_table(),
                style={
                    "display": "flex",
                    "flexDirection": "column",
                    "gap": "10px",
                    "minWidth": "0",
                },
            ),
            style={
                "display": "grid",
                "gridTemplateColumns": "238px minmax(0, 1fr)",
                "gap": "10px",
                "padding": "10px",
                "alignItems": "start",
            },
        ),
        rx.el.div(
            _FOOTER,
            style={
                "padding": "6px 16px 22px",
                "fontFamily": tk.FONT_MONO,
                "fontSize": "10px",
                "color": tk.INK_3,
                "lineHeight": "1.6",
            },
        ),
        style={
            "minHeight": "100vh",
            "background": tk.GROUND,
            "color": tk.INK,
            "display": "flex",
            "flexDirection": "column",
        },
    )
