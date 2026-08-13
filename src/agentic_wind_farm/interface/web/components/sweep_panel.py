"""Setting up a sweep, and the per-condition table it produces.

The rail states what is being varied *and* what is being held, because both define
the result. A gain curve against wind direction at 8 m/s is a different object from
the same curve at 12 m/s, and a chart that only labelled one of them would be
unciteable.
"""

from __future__ import annotations

import reflex as rx

from agentic_wind_farm.interface.web import tokens as tk
from agentic_wind_farm.interface.web.components.ui import (
    card,
    panel_label,
    prose,
    stat_grid,
)
from agentic_wind_farm.interface.web.state import SweepState

_HEADER = {
    "padding": "7px 14px",
    "fontFamily": tk.FONT_DISPLAY,
    "fontSize": "11px",
    "fontWeight": "650",
    "color": tk.INK_2,
    "background": tk.SURFACE_2,
    "borderBottom": f"1px solid {tk.RULE}",
    "position": "sticky",
    "top": "0",
}

_CELL = {
    "padding": "6px 14px",
    "borderBottom": f"1px solid {tk.RULE_SOFT}",
    "fontFamily": tk.FONT_MONO,
    "fontVariantNumeric": "tabular-nums",
    "textAlign": "right",
}


def _axis_tab(label: str, axis: str, active: rx.Var) -> rx.Component:
    return rx.el.button(
        label,
        on_click=SweepState.choose_axis(axis),
        style={
            "flex": "1",
            "border": "none",
            "borderRadius": "3px",
            "padding": "4px 0",
            "fontFamily": tk.FONT_DISPLAY,
            "fontSize": "11.5px",
            "fontWeight": "600",
            "background": rx.cond(active, tk.SURFACE, "transparent"),
            "color": rx.cond(active, tk.INK, tk.INK_3),
        },
    )


def sweep_panel() -> rx.Component:
    return card(
        panel_label("Sweep"),
        prose(
            "Hold the layout fixed, walk one condition across its range, and "
            "re-run every advisor at each step.",
            colour=tk.INK_2,
        ),
        rx.el.div(
            _axis_tab("Direction", "direction", SweepState.is_direction),
            _axis_tab("Speed", "speed", ~SweepState.is_direction),
            style={
                "display": "flex",
                "gap": "2px",
                "background": tk.SURFACE_2,
                "border": f"1px solid {tk.RULE}",
                "borderRadius": "4px",
                "padding": "2px",
                "margin": "12px 0",
            },
        ),
        stat_grid(
            ("range", SweepState.range_label),
            ("steps", SweepState.steps_label),
            ("layout", SweepState.layout_label),
            ("held fixed", SweepState.held_fixed_label),
            marginBottom="12px",
        ),
        rx.el.div(
            rx.el.button(
                SweepState.run_label,
                on_click=SweepState.run,
                disabled=SweepState.running,
                style={
                    "flex": "1",
                    "border": f"1px solid {tk.STEER}",
                    "background": rx.cond(SweepState.running, tk.SURFACE_2, tk.STEER_WASH),
                    "color": tk.STEER,
                    "borderRadius": "3px",
                    "padding": "7px 0",
                    "fontFamily": tk.FONT_DISPLAY,
                    "fontSize": "12px",
                    "fontWeight": "600",
                },
            ),
            rx.el.button(
                "Cancel",
                on_click=SweepState.cancel_run,
                style={
                    "display": rx.cond(SweepState.running, "block", "none"),
                    "border": f"1px solid {tk.RULE}",
                    "background": tk.SURFACE_2,
                    "color": tk.INK_2,
                    "borderRadius": "3px",
                    "padding": "7px 10px",
                    "fontFamily": tk.FONT_DISPLAY,
                    "fontSize": "12px",
                },
            ),
            style={"display": "flex", "gap": "6px", "marginBottom": "8px"},
        ),
        rx.el.div(
            rx.el.div(
                rx.el.div(
                    style={
                        "height": "100%",
                        "width": SweepState.progress_percent,
                        "background": tk.STEER,
                    },
                ),
                style={
                    "height": "4px",
                    "background": tk.SURFACE_2,
                    "borderRadius": "2px",
                    "overflow": "hidden",
                },
            ),
            rx.el.p(
                SweepState.progress_note,
                style={
                    "margin": "4px 0 0",
                    "fontFamily": tk.FONT_MONO,
                    "fontSize": "10px",
                    "color": tk.INK_3,
                    "fontVariantNumeric": "tabular-nums",
                },
            ),
            style={"display": rx.cond(SweepState.running, "block", "none")},
        ),
        rx.el.p(
            "Serial Refine is the reference at every step: exhaustive search is "
            "not affordable across a whole sweep.",
            style={
                "margin": "12px 0 0",
                "fontFamily": tk.FONT_MONO,
                "fontSize": "10px",
                "lineHeight": "1.5",
                "color": tk.INK_3,
            },
        ),
    )


def _row(row: rx.Var) -> rx.Component:
    return rx.el.tr(
        rx.el.td(row["condition"], style={**_CELL, "textAlign": "left", "color": tk.INK}),
        rx.el.td(row["baseline"], style={**_CELL, "color": tk.INK_3}),
        rx.el.td(row["reference"], style={**_CELL, "color": tk.INK_2}),
        rx.el.td(row["reference_gain"], style={**_CELL, "color": tk.SERIES_SR}),
        rx.el.td(row["advisor_gain"], style={**_CELL, "color": tk.SERIES_LLM}),
        rx.el.td(row["captured"], style={**_CELL, "color": row["captured_colour"]}),
    )


def sweep_table() -> rx.Component:
    return rx.el.div(
        rx.el.div(
            "Per-condition results",
            style={
                "padding": "11px 14px 9px",
                "fontFamily": tk.FONT_MONO,
                "fontSize": "10.5px",
                "letterSpacing": ".09em",
                "textTransform": "uppercase",
                "color": tk.INK_3,
            },
        ),
        rx.el.div(
            rx.el.table(
                rx.el.thead(
                    rx.el.tr(
                        rx.el.th(
                            SweepState.column_label,
                            style={**_HEADER, "textAlign": "left"},
                        ),
                        rx.el.th("Aligned (MW)", style={**_HEADER, "textAlign": "right"}),
                        rx.el.th(
                            "Serial refine (MW)", style={**_HEADER, "textAlign": "right"}
                        ),
                        rx.el.th("SR gain", style={**_HEADER, "textAlign": "right"}),
                        rx.el.th("LLM gain", style={**_HEADER, "textAlign": "right"}),
                        rx.el.th("Captured", style={**_HEADER, "textAlign": "right"}),
                    ),
                ),
                rx.el.tbody(rx.foreach(SweepState.rows, _row)),
                style={"borderCollapse": "collapse", "width": "100%", "fontSize": "12.5px"},
            ),
            style={"overflowX": "auto", "maxHeight": "300px", "overflowY": "auto"},
        ),
        style={
            "background": tk.SURFACE,
            "border": f"1px solid {tk.RULE}",
            "borderRadius": "4px",
            "boxShadow": tk.SHADOW,
            "overflow": "hidden",
            "display": rx.cond(SweepState.has_points, "block", "none"),
        },
    )

