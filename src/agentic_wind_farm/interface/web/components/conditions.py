"""The conditions card: wind speed, direction and turbulence.

These three values condition every other number in the workbench, which is why
the card sits at the top of the rail and why each control carries a caption
rather than just a figure. The direction gets a dial as well as a slider: a
bearing is hard to picture from a number, and steering only makes sense once you
can see which way the wakes point.
"""

from __future__ import annotations

import reflex as rx

from agentic_wind_farm.interface.web import tokens as tk
from agentic_wind_farm.interface.web.components.ui import (
    card,
    display,
    labelled_value,
    panel_label,
    slider,
)
from agentic_wind_farm.interface.web.state import ConditionsState, WorkbenchState
from agentic_wind_farm.interface.web.wake_canvas import wind_dial

_NUDGE_STYLE = {
    "border": f"1px solid {tk.RULE}",
    "background": tk.SURFACE_2,
    "color": tk.INK_2,
    "borderRadius": "3px",
    "width": "26px",
    "height": "22px",
    "fontFamily": tk.FONT_MONO,
    "fontSize": "11px",
}


def _caption(text: rx.Var[str] | str, colour: str = tk.INK_3, margin: str = "2px 0 0") -> rx.Component:
    return rx.el.p(
        text,
        style={
            "margin": margin,
            "fontFamily": tk.FONT_MONO,
            "fontSize": "10px",
            "color": colour,
        },
    )


def conditions() -> rx.Component:
    return card(
        panel_label("Conditions"),
        # Wind speed.
        labelled_value("Wind speed", ConditionsState.wind_speed_label),
        slider(
            key=f"ws-{ConditionsState.control_epoch}",
            default_value=ConditionsState.wind_speed.to_string(),
            minimum="0.1",
            maximum="28",
            step="0.1",
            on_change=WorkbenchState.set_wind_speed,
            margin="0 0 2px",
        ),
        _caption(
            ConditionsState.operating_note,
            ConditionsState.operating_colour,
            margin="0 0 14px",
        ),
        # Wind direction: dial, prose, nudges, then a slider for precision.
        labelled_value(
            "Wind direction", ConditionsState.wind_direction_label, margin_bottom="6px"
        ),
        rx.el.div(
            wind_dial(
                wind_direction=ConditionsState.wind_direction,
                on_commit=WorkbenchState.commit_wind_direction,
            ),
            rx.el.div(
                display(
                    ConditionsState.wind_direction_prose,
                    "11.5px",
                    tk.INK_2,
                    lineHeight="1.35",
                ),
                rx.el.div(
                    rx.el.button(
                        "−5",
                        on_click=WorkbenchState.nudge_wind_direction(-5.0),
                        style=_NUDGE_STYLE,
                    ),
                    rx.el.button(
                        "+5",
                        on_click=WorkbenchState.nudge_wind_direction(5.0),
                        style=_NUDGE_STYLE,
                    ),
                    style={"display": "flex", "gap": "4px"},
                ),
                style={
                    "display": "flex",
                    "flexDirection": "column",
                    "gap": "5px",
                    "minWidth": "0",
                },
            ),
            style={
                "display": "flex",
                "gap": "12px",
                "alignItems": "center",
                "marginBottom": "4px",
            },
        ),
        slider(
            key=f"wd-{ConditionsState.control_epoch}",
            default_value=ConditionsState.wind_direction.to_string(),
            minimum="0",
            maximum="359.9",
            step="0.1",
            on_change=WorkbenchState.set_wind_direction,
            margin="0 0 14px",
        ),
        # Turbulence.
        labelled_value("Turbulence intensity", ConditionsState.turbulence_label),
        slider(
            key=f"ti-{ConditionsState.control_epoch}",
            default_value=ConditionsState.turbulence.to_string(),
            minimum="0",
            maximum="0.4",
            step="0.005",
            on_change=WorkbenchState.set_turbulence,
        ),
        _caption("fraction of mean wind speed, not a percentage"),
    )
