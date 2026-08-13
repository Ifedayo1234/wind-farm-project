"""Kept runs: the instrument's memory, and its way out.

A single reading is not a result. The question this tool answers -- how much of the
achievable gain a model finds -- only becomes evidence across conditions, so a run
has to survive changing the wind and coming back. Each entry stores the whole
operating point, and clicking it puts that operating point back on the bench.

The CSV is the boundary of the tool. Everything up to here is a thing to look at;
the export is a thing to cite.
"""

from __future__ import annotations

import reflex as rx

from agentic_wind_farm.interface.web import tokens as tk
from agentic_wind_farm.interface.web.components.ui import (
    card,
    display,
    ghost_button,
    mono,
    prose,
)
from agentic_wind_farm.interface.web.state import HistoryState


def _entry(view: rx.Var) -> rx.Component:
    return rx.el.div(
        rx.el.div(
            # The dot carries the advisor, so the list is scannable by source.
            rx.el.span(
                style={
                    "width": "7px",
                    "height": "7px",
                    "borderRadius": "50%",
                    "background": view["dot"],
                    "flex": "none",
                },
            ),
            display(view["label"], "11.5px", tk.INK, weight="600"),
            rx.el.div(style={"flex": "1"}),
            mono(view["gain"], "11px", view["gain_colour"]),
            style={"display": "flex", "alignItems": "baseline", "gap": "6px"},
        ),
        rx.el.div(
            mono(view["conditions"], "10px", tk.INK_3),
            mono(view["power"], "10px", tk.INK_3),
            mono(view["captured"], "10px", tk.INK_3),
            style={"display": "flex", "gap": "10px", "marginTop": "3px"},
        ),
        on_click=HistoryState.restore(view["index"].to(int)),
        style={
            "border": f"1px solid {tk.RULE_SOFT}",
            "borderRadius": "3px",
            "padding": "7px 9px",
            "cursor": "pointer",
            "background": tk.SURFACE_2,
        },
    )


def run_history() -> rx.Component:
    return card(
        rx.el.div(
            mono(
                "Run history",
                "10.5px",
                tk.INK_3,
                letterSpacing=".09em",
                textTransform="uppercase",
            ),
            rx.el.div(style={"flex": "1"}),
            ghost_button("Keep run", HistoryState.keep_run, padding="3px 9px"),
            ghost_button("CSV", HistoryState.export_csv, padding="3px 9px"),
            style={
                "display": "flex",
                "alignItems": "baseline",
                "gap": "8px",
                "marginBottom": "9px",
            },
        ),
        rx.cond(
            HistoryState.has_entries,
            rx.el.div(
                rx.foreach(HistoryState.entry_views, _entry),
                style={
                    "display": "flex",
                    "flexDirection": "column",
                    "gap": "6px",
                    "maxHeight": "270px",
                    "overflowY": "auto",
                },
            ),
            prose(HistoryState.empty_note, colour=tk.INK_3),
        ),
    )
