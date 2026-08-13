"""The workbench screen.

A dominant left region holding the canvas, a fixed-width right rail of results and
advisors, and the per-turbine table spanning the full width beneath both.

Two things about the grid are load-bearing rather than incidental.

The right rail is narrower than the design's 322 px, at 272 px. The canvas is the
thing being read most of the time, and the rail's cards are all label-and-value
rows and prose that re-wrap happily; 272 px still leaves 246 px of content width
against a widest row of about 205 px.

Row one is explicitly ``stretch``, which is what closes the gap between the chart
and the table. The row's height comes from whichever column is taller -- normally
the left rail -- and stretching lets the centre column inherit it so the chart's
``flex: 1`` has something to expand into. The design prototype did this by
measuring the rail with a ResizeObserver and setting an explicit pixel height;
grid alignment gets it for free. With ``start`` here instead, the chart sits at its
170 px minimum and leaves a few hundred pixels of dead space below it.
"""

from __future__ import annotations

import reflex as rx

from agentic_wind_farm.interface.web import tokens as tk
from agentic_wind_farm.interface.web.components.advisor import advisor
from agentic_wind_farm.interface.web.components.conditions import conditions
from agentic_wind_farm.interface.web.components.farm_summary import farm_summary
from agentic_wind_farm.interface.web.components.header import header
from agentic_wind_farm.interface.web.components.layout_canvas import layout_canvas
from agentic_wind_farm.interface.web.components.power_curve import power_curve
from agentic_wind_farm.interface.web.components.reference_optimum import (
    reference_optimum,
)
from agentic_wind_farm.interface.web.components.results_table import results_table
from agentic_wind_farm.interface.web.components.run_history import run_history
from agentic_wind_farm.interface.web.components.search_budget import search_budget
from agentic_wind_farm.interface.web.components.selected_turbine import selected_turbine
from agentic_wind_farm.interface.web.components.ui import card, panel_label, prose
from agentic_wind_farm.interface.web.state import WorkbenchState

_FOOTER = (
    "Wake model calibrated to the specification's reference case · NREL 5 MW, "
    "rotor 126 m, hub 90 m · Gaussian deficit with yaw deflection, sum-of-squares "
    "superposition · figures come from the analytic stand-in, not FLORIS."
)


def _placeholder(title: str, note: str) -> rx.Component:
    """A panel that is not built yet, labelled as such rather than left blank."""
    return card(
        panel_label(title),
        prose(note, colour=tk.INK_3),
    )


def workbench() -> rx.Component:
    return rx.el.div(
        header("/"),
        # Arrow-key yaw nudging, registered on the window so it works without the
        # user having to find something to focus first.
        rx.window_event_listener(on_key_down=WorkbenchState.nudge_selected_yaw),
        rx.el.div(
            # Left region: rail plus canvas, then the table spanning both.
            rx.el.div(
                rx.el.div(
                    conditions(),
                    selected_turbine(),
                    search_budget(),
                    style={
                        "display": "flex",
                        "flexDirection": "column",
                        "gap": "10px",
                        "gridColumn": "1",
                        "gridRow": "1",
                    },
                ),
                rx.el.div(
                    layout_canvas(),
                    power_curve(),
                    style={
                        "display": "flex",
                        "flexDirection": "column",
                        "gap": "10px",
                        "minWidth": "0",
                        "gridColumn": "2",
                        "gridRow": "1",
                    },
                ),
                rx.el.div(
                    results_table(),
                    # The table's eight nowrap headers carry ~600 px of
                    # min-content. Spanning a minmax(0, 1fr) track already
                    # resolves this item's automatic minimum to zero, but saying
                    # so makes it engine-independent -- and guarantees the
                    # overflow-x scroller inside the card is what absorbs the
                    # table's width rather than the page.
                    style={"gridColumn": "1 / 3", "gridRow": "2", "minWidth": "0"},
                ),
                style={
                    "display": "grid",
                    "gridTemplateColumns": "238px minmax(0, 1fr)",
                    "gap": "10px",
                    # Not "start": the centre column has to inherit the row's
                    # height for the chart to fill it. See the module docstring.
                    "alignItems": "stretch",
                    "minWidth": "0",
                },
            ),
            # Right rail.
            rx.el.div(
                farm_summary(),
                reference_optimum(),
                advisor(),
                run_history(),
                style={"display": "flex", "flexDirection": "column", "gap": "10px"},
            ),
            style={
                "display": "grid",
                "gridTemplateColumns": "minmax(0, 1fr) 272px",
                "gap": "10px",
                "padding": "10px",
                # The rail sizes to its content and the left region takes the rest,
                # so "start" is right here -- a rail shorter than the canvas should
                # not have its last card stretched down the page.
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
