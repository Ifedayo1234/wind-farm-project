"""The farm summary: what the farm is making, and what steering is worth.

The layout is a deliberate hierarchy. Farm power is the largest number on the
screen because it is the one figure the whole instrument exists to move. The gain
sits under it, coloured, because a number without a direction is not a result.
The wake-loss breakdown is smaller again, and the "most waked" bars are last
because they answer "where would I look next" rather than "what happened".
"""

from __future__ import annotations

import reflex as rx

from agentic_wind_farm.interface.web import tokens as tk
from agentic_wind_farm.interface.web.components.ui import (
    callout,
    card,
    display,
    mono,
    panel_label,
    prose,
    stat_grid,
)
from agentic_wind_farm.interface.web.state import SummaryState, WorkbenchState


def _waked_bar(bar: rx.Var) -> rx.Component:
    """One turbine's wake loss as a bar. Clicking it selects that turbine.

    The bar is the point: four numbers in a column are hard to rank at a glance,
    four bars are not.
    """
    return rx.el.div(
        mono(bar["name"], "11px", tk.INK_2, width="26px"),
        rx.el.span(
            rx.el.span(
                style={
                    "display": "block",
                    "height": "100%",
                    "width": bar["width"],
                    "background": bar["colour"],
                },
            ),
            style={
                "flex": "1",
                "height": "7px",
                "background": tk.SURFACE_2,
                "borderRadius": "2px",
                "overflow": "hidden",
                "display": "block",
            },
        ),
        mono(bar["loss"], "11px", tk.INK, width="44px", textAlign="right"),
        on_click=WorkbenchState.select(bar["id"].to(int)),
        style={
            "display": "flex",
            "alignItems": "center",
            "gap": "8px",
            "cursor": "pointer",
        },
    )


def farm_summary() -> rx.Component:
    return card(
        panel_label("Farm summary", margin_bottom="8px"),
        # The headline figure.
        rx.el.div(
            mono(
                SummaryState.farm_power,
                "34px",
                tk.INK,
                letterSpacing="-.03em",
                lineHeight="1",
            ),
            mono("MW", "13px", tk.INK_3),
            style={"display": "flex", "alignItems": "baseline", "gap": "6px"},
        ),
        # What steering bought, and whether it bought anything.
        rx.el.div(
            mono(
                SummaryState.gain_percent_text,
                "19px",
                SummaryState.gain_colour,
                letterSpacing="-.02em",
            ),
            display(
                SummaryState.gain_word,
                "12.5px",
                SummaryState.gain_colour,
                weight="600",
            ),
            style={
                "display": "flex",
                "alignItems": "baseline",
                "gap": "7px",
                "margin": "10px 0 2px",
            },
        ),
        rx.el.p(
            SummaryState.gain_detail,
            style={
                "margin": "0 0 12px",
                "fontFamily": tk.FONT_MONO,
                "fontSize": "10.5px",
                "color": tk.INK_3,
                "fontVariantNumeric": "tabular-nums",
            },
        ),
        stat_grid(
            ("farm wake loss", SummaryState.farm_loss),
            ("clean-air total", SummaryState.clean_total),
            ("turbines", SummaryState.turbine_count.to_string()),
            paddingTop="10px",
            borderTop=f"1px solid {tk.RULE_SOFT}",
        ),
        panel_label("Most waked", margin_bottom="6px", colour=tk.INK_3),
        rx.cond(
            SummaryState.nothing_is_waked,
            callout(
                prose(
                    "Nothing is waked. No machine sits downstream of another at this "
                    "wind direction, so there is no wake loss to recover — steering "
                    "can only lose power here.",
                ),
            ),
            rx.el.div(
                rx.foreach(SummaryState.waked_bars, _waked_bar),
                style={"display": "flex", "flexDirection": "column", "gap": "4px"},
            ),
        ),
        style={"marginTop": "0"},
    )
