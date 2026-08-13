"""The selected turbine: its yaw, and what that yaw is costing it.

The yaw slider is the instrument's one direct control, so it gets the whole card.
The three figures beneath it repeat the machine's row in the table on purpose --
this card is for working on one turbine, and having to find its row again after
every nudge would be worse than showing three numbers twice.

The empty state matters as much as the populated one. With nothing selected there
is no sensible slider position, so the card says what to do instead of offering a
control that would silently apply to nothing.
"""

from __future__ import annotations

import reflex as rx

from agentic_wind_farm.interface.web import tokens as tk
from agentic_wind_farm.interface.web.components.ui import (
    card,
    display,
    labelled_value,
    mono,
    panel_label,
    prose,
    slider,
)
from agentic_wind_farm.interface.web.state import SelectionState, WorkbenchState

_BUTTON_STYLE = {
    "border": f"1px solid {tk.RULE}",
    "background": tk.SURFACE_2,
    "borderRadius": "3px",
    "padding": "5px 0",
    "fontFamily": tk.FONT_DISPLAY,
    "fontSize": "11.5px",
}


def _scale_marks() -> rx.Component:
    """The slider's endpoints and centre, so the range is legible at a glance."""
    return rx.el.div(
        mono("−30°", "9.5px", tk.INK_3),
        mono("0°", "9.5px", tk.INK_3),
        mono("+30°", "9.5px", tk.INK_3),
        style={
            "display": "flex",
            "justifyContent": "space-between",
            "margin": "-2px 0 6px",
        },
    )


def _readout() -> rx.Component:
    rows = [
        ("power", SelectionState.selected_power),
        ("clean air", SelectionState.selected_clean),
        ("wake loss", SelectionState.selected_loss),
    ]
    children: list[rx.Component] = []
    for label, value in rows:
        children.append(mono(label, "11px", tk.INK_2))
        children.append(mono(value, "11px", tk.INK, textAlign="right"))
    return rx.el.div(
        *children,
        style={
            "display": "grid",
            "gridTemplateColumns": "1fr 1fr",
            "gap": "6px 10px",
            "marginBottom": "12px",
        },
    )


def _populated() -> rx.Component:
    return rx.el.div(
        rx.el.div(
            display(SelectionState.selected_name, "15px", tk.INK, weight="650"),
            mono(SelectionState.selected_position, "11px", tk.INK_3),
            style={
                "display": "flex",
                "justifyContent": "space-between",
                "alignItems": "baseline",
                "marginBottom": "8px",
            },
        ),
        labelled_value(
            "Yaw",
            SelectionState.selected_yaw_label,
            value_size="13px",
            value_colour=SelectionState.selected_yaw_colour,
        ),
        slider(
            # The selection is part of the key as well as the epoch: picking a
            # different turbine must move the thumb to *its* angle.
            key=f"yaw-{SelectionState.selected_id}-{SelectionState.control_epoch}",
            default_value=SelectionState.selected_yaw.to_string(),
            minimum="-30",
            maximum="30",
            step="0.5",
            on_change=WorkbenchState.set_selected_yaw,
            stop_key_propagation=True,
        ),
        _scale_marks(),
        # Reserved height, so the card does not jump when the note appears.
        rx.el.p(
            SelectionState.selected_bound_note,
            style={
                "margin": "0 0 10px",
                "fontFamily": tk.FONT_MONO,
                "fontSize": "10px",
                "color": tk.STAT_WARN,
                "minHeight": "13px",
            },
        ),
        _readout(),
        rx.el.div(
            rx.el.button(
                "Reset to aligned",
                on_click=WorkbenchState.reset_selected_yaw,
                style={**_BUTTON_STYLE, "flex": "1", "color": tk.INK_2},
            ),
            rx.el.button(
                "Delete",
                on_click=WorkbenchState.delete_selected,
                style={**_BUTTON_STYLE, "padding": "5px 10px", "color": tk.STAT_CRIT},
            ),
            style={"display": "flex", "gap": "6px"},
        ),
        rx.el.p(
            "← → nudge 0.5° · shift for 5°",
            style={
                "margin": "8px 0 0",
                "fontFamily": tk.FONT_MONO,
                "fontSize": "10px",
                "color": tk.INK_3,
            },
        ),
    )


def selected_turbine() -> rx.Component:
    return card(
        panel_label("Selected turbine"),
        rx.cond(
            SelectionState.has_selection,
            _populated(),
            prose(
                "Nothing selected. Click a turbine on the canvas or a row in the table.",
                "12px",
                tk.INK_3,
            ),
        ),
    )
