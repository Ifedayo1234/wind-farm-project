"""Gain over the aligned baseline, across a whole range of conditions.

Two series and a zero line. The zero line is the aligned baseline, and it is the
most important thing on the chart: without it "gain" has no reference and a series
sitting just above it looks the same as one sitting well above it. Anywhere the
series touch zero, steering had nothing to offer -- which is a result, not a gap in
the data.

The distance between the two series is the answer to the project's question, read
across conditions rather than at one point.
"""

from __future__ import annotations

import reflex as rx

from agentic_wind_farm.interface.web import tokens as tk
from agentic_wind_farm.interface.web.components.ui import mono, prose
from agentic_wind_farm.interface.web.geometry import SWEEP_PLOT, SWEEP_VIEW
from agentic_wind_farm.interface.web.state import SweepState

_VIEW_W, _VIEW_H = SWEEP_VIEW
_LEFT, _RIGHT, _TOP, _BOTTOM = SWEEP_PLOT


def _legend_entry(label: str, colour: str, dashed: bool = False) -> rx.Component:
    return rx.el.span(
        rx.el.span(
            style=(
                {"width": "14px", "height": "0", "borderTop": f"2px dashed {colour}"}
                if dashed
                else {"width": "14px", "height": "2px", "background": colour}
            ),
        ),
        label,
        style={
            "display": "flex",
            "alignItems": "center",
            "gap": "5px",
            "fontFamily": tk.FONT_MONO,
            "fontSize": "10.5px",
            "color": tk.INK_2,
        },
    )


def _label(text: rx.Var[str] | str, left: str, top: str, **extra: str) -> rx.Component:
    return rx.el.span(
        text,
        style={
            "position": "absolute",
            "left": left,
            "top": top,
            "transform": "translate(-100%,-50%)",
            "fontFamily": tk.FONT_MONO,
            "fontSize": "10px",
            "color": tk.INK_3,
            "fontVariantNumeric": "tabular-nums",
            "whiteSpace": "nowrap",
            **extra,
        },
    )


def _tick(tick: rx.Var) -> rx.Component:
    return rx.el.span(
        tick["label"],
        style={
            "position": "absolute",
            "left": tick["left"],
            "top": "95%",
            "transform": "translate(-50%,0)",
            "fontFamily": tk.FONT_MONO,
            "fontSize": "10px",
            "color": tk.INK_3,
            "fontVariantNumeric": "tabular-nums",
            "whiteSpace": "nowrap",
        },
    )


def _series(points: rx.Var[str], colour: str, dashed: bool = False) -> rx.Component:
    style = {
        "fill": "none",
        "stroke": colour,
        "strokeWidth": "2.2",
        "strokeLinejoin": "round",
    }
    if dashed:
        style["strokeDasharray"] = "5 4"
    return rx.el.svg.polyline(points=points, style=style)


def _plot() -> rx.Component:
    frame = {"stroke": tk.RULE, "strokeWidth": "1"}
    return rx.el.svg(
        rx.el.svg.line(x1=str(_LEFT), y1=str(_TOP), x2=str(_LEFT), y2=str(_BOTTOM), style=frame),
        rx.el.svg.line(x1=str(_LEFT), y1=str(_BOTTOM), x2=str(_RIGHT), y2=str(_BOTTOM), style=frame),
        # The aligned baseline.
        rx.el.svg.line(
            x1=str(_LEFT),
            y1=SweepState.zero_line_y,
            x2=str(_RIGHT),
            y2=SweepState.zero_line_y,
            style={"stroke": tk.INK_3, "strokeWidth": "1", "strokeDasharray": "4 4"},
        ),
        _series(SweepState.reference_points, tk.SERIES_SR),
        # Dashed, so the two are distinguishable without relying on colour alone.
        _series(SweepState.advisor_points, tk.SERIES_LLM, dashed=True),
        view_box=f"0 0 {_VIEW_W:.0f} {_VIEW_H:.0f}",
        style={"width": "100%", "height": "auto", "display": "block"},
    )


def sweep_chart() -> rx.Component:
    return rx.el.div(
        rx.el.div(
            mono(
                "Gain over the aligned baseline",
                "10.5px",
                tk.INK_3,
                letterSpacing=".09em",
                textTransform="uppercase",
            ),
            rx.el.div(style={"flex": "1"}),
            _legend_entry("serial refine", tk.SERIES_SR),
            _legend_entry("llm", tk.SERIES_LLM),
            _legend_entry("aligned", tk.INK_3, dashed=True),
            style={
                "display": "flex",
                "alignItems": "baseline",
                "gap": "14px",
                "marginBottom": "8px",
                "flexWrap": "wrap",
            },
        ),
        rx.el.div(
            _plot(),
            _label(SweepState.gain_max_label, "4.79%", "5.67%"),
            _label(
                "0.0%",
                "4.79%",
                SweepState.zero_label_top,
                opacity=SweepState.zero_label_opacity,
            ),
            _label(SweepState.gain_min_label, "4.79%", "92.9%"),
            rx.foreach(SweepState.x_ticks, _tick),
            style={"position": "relative"},
        ),
        rx.el.p(
            SweepState.axis_caption,
            style={
                "margin": "16px 0 0",
                "textAlign": "center",
                "fontFamily": tk.FONT_MONO,
                "fontSize": "10px",
                "color": tk.INK_3,
            },
        ),
        rx.cond(
            SweepState.has_points,
            rx.el.p(
                SweepState.finding_text,
                style={
                    "margin": "6px 0 0",
                    "fontFamily": tk.FONT_DISPLAY,
                    "fontSize": "12px",
                    "lineHeight": "1.5",
                    "color": tk.INK_2,
                    "maxWidth": "70ch",
                },
            ),
            prose(
                "No sweep run yet. The chart fills in as each condition is solved.",
                "12px",
                tk.INK_3,
            ),
        ),
        style={
            "background": tk.SURFACE,
            "border": f"1px solid {tk.RULE}",
            "borderRadius": "4px",
            "boxShadow": tk.SHADOW,
            "padding": tk.PAD,
        },
    )
