"""How expensive an exhaustive search would be, before you start one.

The candidate count is exponential in the number of adjustable turbines --
``angles ** turbines`` -- so the search does not gradually slow down, it becomes
impossible between one turbine and the next. This card puts that number in front
of you while you are still choosing, which is the only point at which it is
actionable.

When it *is* over the ceiling the card says what to do about it rather than just
refusing. All three routes out are real, and the third one changes the answer's
meaning, which is why it is named rather than done silently.
"""

from __future__ import annotations

import reflex as rx

from agentic_wind_farm.interface.web import tokens as tk
from agentic_wind_farm.interface.web.components.ui import (
    callout,
    card,
    labelled_value,
    mono,
    panel_label,
    prose,
    slider,
)
from agentic_wind_farm.interface.web.state import YAW_STEPS, SearchState

_WAYS_OUT = (
    "coarsen the yaw step",
    "adjust fewer turbines",
    "switch to Serial Refine",
)


def _chip() -> rx.Component:
    """Feasible, slow, or impossible -- as a word, not just a colour."""
    return rx.el.div(
        rx.el.span(
            style={
                "width": "6px",
                "height": "6px",
                "borderRadius": "50%",
                "background": "currentColor",
            },
        ),
        SearchState.budget_chip,
        style={
            "display": "inline-flex",
            "alignItems": "center",
            "gap": "6px",
            "fontFamily": tk.FONT_MONO,
            "fontSize": "10.5px",
            "letterSpacing": ".04em",
            "textTransform": "uppercase",
            "padding": "2px 8px",
            "borderRadius": "100px",
            "border": f"1px solid {SearchState.budget_chip_border}",
            "background": tk.SURFACE_2,
            "color": SearchState.budget_colour,
            "marginBottom": "12px",
        },
    )


def _adjustable_chip(chip: rx.Var) -> rx.Component:
    return rx.el.button(
        chip["name"],
        on_click=SearchState.toggle_adjustable(chip["id"].to(int)),
        style={
            "border": f"1px solid {chip['border']}",
            "background": chip["background"],
            "color": chip["colour"],
            "borderRadius": "3px",
            "padding": "2px 7px",
            "fontFamily": tk.FONT_MONO,
            "fontSize": "10.5px",
        },
    )


def _set_button(label: str, handler) -> rx.Component:
    return rx.el.button(
        label,
        on_click=handler,
        style={
            "flex": "1",
            "border": f"1px solid {tk.RULE}",
            "background": tk.SURFACE_2,
            "color": tk.INK_2,
            "borderRadius": "3px",
            "padding": "4px 0",
            "fontFamily": tk.FONT_DISPLAY,
            "fontSize": "11px",
        },
    )


def search_budget() -> rx.Component:
    return card(
        panel_label("Search budget"),
        rx.el.div(
            mono(
                SearchState.candidate_count_label,
                "20px",
                SearchState.budget_colour,
                letterSpacing="-.02em",
            ),
            mono("candidates", "10.5px", tk.INK_3),
            style={
                "display": "flex",
                "alignItems": "baseline",
                # Both spans are unbreakable, and a seven-digit count at 20 px
                # plus the word needs more than the rail's usable width. Seven
                # digits is reachable in the case the design highlights: three
                # adjustable turbines at a 0.5 degree step is 1,771,561. Wrapping
                # drops the word below the number rather than out of the card.
                "flexWrap": "wrap",
                "gap": "8px",
                "marginBottom": "2px",
            },
        ),
        _chip(),
        labelled_value("Yaw step", SearchState.yaw_step_label, value_size="12px"),
        # Discrete, because the affordable steps are a short list rather than a
        # continuum: the count changes by orders of magnitude between them.
        slider(
            key=f"step-{SearchState.control_epoch}",
            default_value=SearchState.step_index.to_string(),
            minimum="0",
            maximum=str(len(YAW_STEPS) - 1),
            step="1",
            on_change=SearchState.set_step_index,
            marginBottom="10px",
        ),
        panel_label("Adjustable turbines", margin_bottom="6px"),
        rx.el.div(
            rx.foreach(SearchState.adjustable_chips, _adjustable_chip),
            style={"display": "flex", "flexWrap": "wrap", "gap": "4px", "marginBottom": "8px"},
        ),
        rx.el.div(
            _set_button("All", SearchState.adjust_all),
            _set_button("None", SearchState.adjust_none),
            style={"display": "flex", "gap": "6px"},
        ),
        rx.cond(
            SearchState.budget_over_ceiling,
            callout(
                mono(
                    "Search too large",
                    "10px",
                    tk.INK_2,
                    letterSpacing=".08em",
                    textTransform="uppercase",
                ),
                prose(SearchState.budget_over_text, colour=tk.INK_2),
                rx.el.ul(
                    *[
                        rx.el.li(
                            way,
                            style={
                                "fontFamily": tk.FONT_DISPLAY,
                                "fontSize": "11.5px",
                                "lineHeight": "1.5",
                                "color": tk.INK_2,
                            },
                        )
                        for way in _WAYS_OUT
                    ],
                    style={"margin": "6px 0 0", "paddingLeft": "15px"},
                ),
                accent=tk.STEER,
                background=tk.STEER_WASH,
                marginTop="12px",
            ),
        ),
    )
