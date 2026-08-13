"""Per-turbine results, sortable.

The table is where a claim gets checked. The summary says the farm gained; this
says which machine paid for it and which one benefited, which is the part that
goes in a thesis. Hence the delta column measured against the aligned baseline,
and the wake-loss column that excludes the yaw penalty -- a yawed rotor in clean
air has lost power but not to a wake, and conflating the two would hide the
mechanism.
"""

from __future__ import annotations

import reflex as rx

from agentic_wind_farm.interface.web import tokens as tk
from agentic_wind_farm.interface.web.components.ui import mono
from agentic_wind_farm.interface.web.state import TableState, WorkbenchState

_HEADER_STYLE = {
    "padding": "7px 14px",
    "fontFamily": tk.FONT_DISPLAY,
    "fontSize": "11px",
    "fontWeight": "650",
    "color": tk.INK_2,
    "background": tk.SURFACE_2,
    "borderBottom": f"1px solid {tk.RULE}",
    "whiteSpace": "nowrap",
}

_CELL_STYLE = {
    "padding": "7px 14px",
    "borderBottom": f"1px solid {tk.RULE_SOFT}",
    "fontFamily": tk.FONT_MONO,
    "fontVariantNumeric": "tabular-nums",
}


def _sortable(label: str, key: str, align: str = "right") -> rx.Component:
    return rx.el.th(
        label,
        on_click=TableState.sort_by(key),
        style={**_HEADER_STYLE, "textAlign": align, "cursor": "pointer"},
    )


def _fixed(label: str, align: str = "right") -> rx.Component:
    """A column with no meaningful order, so it gets no sort affordance."""
    return rx.el.th(label, style={**_HEADER_STYLE, "textAlign": align})


def _cell(value: rx.Var[str], colour: str) -> rx.Component:
    return rx.el.td(value, style={**_CELL_STYLE, "textAlign": "right", "color": colour})


def _row(row: rx.Var) -> rx.Component:
    return rx.el.tr(
        rx.el.td(
            row["name"],
            style={
                **_CELL_STYLE,
                "textAlign": "left",
                "fontSize": "12px",
                "color": row["name_colour"],
            },
        ),
        _cell(row["x"], tk.INK_2),
        _cell(row["y"], tk.INK_2),
        _cell(row["yaw"], row["yaw_colour"]),
        _cell(row["power"], tk.INK),
        _cell(row["clean"], tk.INK_3),
        _cell(row["loss"], tk.INK_2),
        _cell(row["delta"], row["delta_colour"]),
        on_click=WorkbenchState.select(row["id"].to(int)),
        style={"cursor": "pointer", "background": row["row_background"]},
    )


def results_table() -> rx.Component:
    return rx.el.div(
        rx.el.div(
            mono("Per-turbine results", "10.5px", tk.INK_3, letterSpacing=".09em", textTransform="uppercase"),
            rx.el.div(style={"flex": "1"}),
            mono(
                "Δ measured against the aligned baseline · click a header to sort",
                "10px",
                tk.INK_3,
            ),
            style={
                "display": "flex",
                "alignItems": "baseline",
                "gap": "10px",
                "padding": "11px 14px 9px",
            },
        ),
        rx.cond(
            WorkbenchState.has_turbines,
            rx.el.div(
                rx.el.table(
                    rx.el.thead(
                        rx.el.tr(
                            _sortable("Turbine", "index", align="left"),
                            _sortable("x (D)", "x"),
                            _sortable("y (D)", "y"),
                            _sortable("Yaw", "yaw"),
                            _sortable("Power (MW)", "power"),
                            _fixed("Clean air"),
                            _sortable("Wake loss", "loss"),
                            _fixed("Δ vs baseline"),
                        ),
                    ),
                    rx.el.tbody(rx.foreach(TableState.rows, _row)),
                    style={
                        "borderCollapse": "collapse",
                        "width": "100%",
                        "fontSize": "12.5px",
                    },
                ),
                style={"overflowX": "auto"},
            ),
            rx.el.div(
                "No turbines placed.",
                style={
                    "padding": "22px 14px",
                    "fontFamily": tk.FONT_DISPLAY,
                    "fontSize": "12px",
                    "color": tk.INK_3,
                },
            ),
        ),
        style={
            "background": tk.SURFACE,
            "border": f"1px solid {tk.RULE}",
            "borderRadius": "4px",
            "boxShadow": tk.SHADOW,
            "overflow": "hidden",
        },
    )
