"""The reference optimum: the best setting a search can find.

This is the number the whole instrument is built to compare against. An advisor's
recommendation only means something next to what was actually available, so this
card answers "what was on the table" and the advisor's scorecard answers "how much
of it did the model find".

The two methods are offered rather than chosen automatically because they are
different claims. Exhaustive search is ground truth and stops existing past three
adjustable turbines; serial refine scales to sixteen and can settle in a local
maximum. A captured percentage measured against a near-optimal reference is not
the same statement as one measured against the exact answer, so the card names
which was used and the scorecard repeats it.

"On the limit" gets a callout of its own for the same reason: an angle sitting on
the load limit means the search ran out of room, not that it found a peak.
"""

from __future__ import annotations

import reflex as rx

from agentic_wind_farm.interface.web import tokens as tk
from agentic_wind_farm.interface.web.components.ui import (
    callout,
    card,
    mono,
    panel_label,
    prose,
    stat_grid,
)
from agentic_wind_farm.interface.web.state import SearchState


def _method_tab(label: str, method: str, active: rx.Var) -> rx.Component:
    return rx.el.button(
        label,
        on_click=SearchState.choose_method(method),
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


def _progress() -> rx.Component:
    return rx.el.div(
        rx.el.div(
            rx.el.div(
                style={
                    "height": "100%",
                    "width": SearchState.progress_percent,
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
            SearchState.progress_note,
            style={
                "margin": "4px 0 0",
                "fontFamily": tk.FONT_MONO,
                "fontSize": "10px",
                "color": tk.INK_3,
                "fontVariantNumeric": "tabular-nums",
            },
        ),
        style={"margin": "-4px 0 10px", "display": rx.cond(SearchState.running, "block", "none")},
    )


def _result() -> rx.Component:
    return rx.el.div(
        stat_grid(
            ("farm power", SearchState.result_power),
            ("gain vs aligned", SearchState.result_gain),
            ("angles", SearchState.result_angles),
            ("solved in", SearchState.result_elapsed),
        ),
        rx.cond(
            SearchState.result_at_bound,
            callout(
                mono(
                    "On the limit",
                    "10px",
                    tk.INK_2,
                    letterSpacing=".08em",
                    textTransform="uppercase",
                ),
                prose(SearchState.bound_warning, colour=tk.INK_2),
                accent=tk.STAT_WARN,
                background=tk.STEER_WASH,
                marginTop="9px",
            ),
        ),
        rx.el.button(
            "Apply to farm",
            on_click=SearchState.apply_result,
            style={
                "width": "100%",
                "marginTop": "9px",
                "border": f"1px solid {tk.RULE}",
                "background": tk.SURFACE_2,
                "color": tk.INK_2,
                "borderRadius": "3px",
                "padding": "5px 0",
                "fontFamily": tk.FONT_DISPLAY,
                "fontSize": "11.5px",
            },
        ),
        style={"borderTop": f"1px solid {tk.RULE_SOFT}", "paddingTop": "9px"},
    )


def reference_optimum() -> rx.Component:
    return card(
        panel_label("Reference optimum", colour=tk.STEER),
        rx.el.div(
            _method_tab("Exhaustive", "exhaustive", SearchState.is_exhaustive),
            _method_tab("Serial refine", "serial", ~SearchState.is_exhaustive),
            style={
                "display": "flex",
                "gap": "2px",
                "background": tk.SURFACE_2,
                "border": f"1px solid {tk.RULE}",
                "borderRadius": "4px",
                "padding": "2px",
                "marginBottom": "8px",
            },
        ),
        rx.el.p(
            SearchState.method_blurb,
            style={
                "margin": "0 0 9px",
                "fontFamily": tk.FONT_DISPLAY,
                "fontSize": "11px",
                "lineHeight": "1.45",
                "color": tk.INK_3,
            },
        ),
        rx.el.div(
            rx.el.button(
                SearchState.run_label,
                on_click=SearchState.run_search,
                disabled=SearchState.run_disabled,
                style={
                    "flex": "1",
                    "border": f"1px solid {tk.STEER}",
                    "background": rx.cond(
                        SearchState.run_disabled, tk.SURFACE_2, tk.STEER_WASH
                    ),
                    "color": tk.STEER,
                    "borderRadius": "3px",
                    "padding": "6px 0",
                    "fontFamily": tk.FONT_DISPLAY,
                    "fontSize": "12px",
                    "fontWeight": "600",
                    "opacity": rx.cond(SearchState.run_disabled, "0.45", "1"),
                },
            ),
            rx.el.button(
                "Cancel",
                on_click=SearchState.cancel_search,
                style={
                    "display": rx.cond(SearchState.running, "block", "none"),
                    "border": f"1px solid {tk.RULE}",
                    "background": tk.SURFACE_2,
                    "color": tk.INK_2,
                    "borderRadius": "3px",
                    "padding": "6px 10px",
                    "fontFamily": tk.FONT_DISPLAY,
                    "fontSize": "12px",
                },
            ),
            style={"display": "flex", "gap": "6px", "marginBottom": "10px"},
        ),
        _progress(),
        rx.cond(SearchState.has_result, _result()),
    )
