"""The layout canvas card: a toolbar, and the wrapped canvas beneath it.

The canvas itself is a local JSX component -- see ``wake_canvas.jsx`` -- because
placing and dragging turbines is a per-frame interaction. Everything in this
module is the frame around it: the presets that give you something to work with,
and the label toggle the design added because at sixteen turbines permanent
labels collide.
"""

from __future__ import annotations

import reflex as rx
from reflex.style import resolved_color_mode

from agentic_wind_farm.interface.web import tokens as tk
from agentic_wind_farm.interface.web.components.ui import ghost_button, mono
from agentic_wind_farm.interface.web.state import CanvasState, WorkbenchState
from agentic_wind_farm.interface.web.wake_canvas import wake_canvas

_PRESETS = (
    ("Row", "row"),
    ("3×3", "grid3"),
    ("4×4", "grid4"),
    ("Reference", "reference"),
)


def _toolbar() -> rx.Component:
    return rx.el.div(
        mono(
            "Layout canvas",
            "10.5px",
            tk.FLOW,
            letterSpacing=".09em",
            textTransform="uppercase",
        ),
        mono(CanvasState.capacity_note, "10px", tk.INK_3, whiteSpace="nowrap"),
        rx.el.div(style={"flex": "1", "minWidth": "12px"}),
        rx.el.label(
            rx.el.input(
                type="checkbox",
                checked=CanvasState.show_labels,
                on_change=CanvasState.toggle_labels,
                style={"accentColor": tk.STEER, "margin": "0"},
            ),
            "per-turbine labels",
            style={
                "display": "flex",
                "alignItems": "center",
                "gap": "5px",
                "fontFamily": tk.FONT_MONO,
                "fontSize": "10.5px",
                "color": tk.INK_2,
                "cursor": "pointer",
            },
        ),
        ghost_button("Add turbine", WorkbenchState.append_turbine, padding="3px 9px"),
        *[
            ghost_button(label, WorkbenchState.load_preset(name), padding="3px 9px")
            for label, name in _PRESETS
        ],
        style={
            "display": "flex",
            "alignItems": "center",
            "flexWrap": "wrap",
            "gap": "8px 10px",
            "padding": "2px 4px 8px",
        },
    )


def layout_canvas() -> rx.Component:
    return rx.el.div(
        _toolbar(),
        wake_canvas(
            turbines=CanvasState.canvas_turbines,
            wind_speed=CanvasState.wind_speed,
            wind_direction=CanvasState.wind_direction,
            turbulence_intensity=CanvasState.turbulence,
            selected_id=CanvasState.selected_id,
            show_labels=CanvasState.show_labels,
            at_capacity=CanvasState.at_capacity,
            # A frontend-only Var, so the backend never learns the colour mode.
            # Resolved rather than raw: the raw value can be "system", and the
            # canvas needs to know which of the two palettes is actually live in
            # order to re-read the CSS custom properties.
            colour_mode=resolved_color_mode,
            on_place=WorkbenchState.place_turbine,
            on_move=WorkbenchState.move_turbine,
            on_select=WorkbenchState.select,
        ),
        style={
            "background": tk.SURFACE,
            "border": f"1px solid {tk.RULE}",
            "borderRadius": "4px",
            "boxShadow": tk.SHADOW,
            "padding": "8px",
            "flex": "none",
        },
    )
