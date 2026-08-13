"""Farm power as the selected turbine sweeps its yaw range.

The farm summary says what the current setting is worth. This says what every
other setting would have been worth, which is the difference between a number and
an argument -- you can see whether the optimum is a sharp peak worth chasing or a
plateau where the exact angle hardly matters, and how much of the curve sits above
the aligned baseline at all.

Drawn as SVG by hand. Reflex's SVG elements do not declare presentation
attributes such as ``stroke`` or ``stroke-dasharray``, so those go through
``style`` -- they are valid CSS on SVG, and emotion passes them through.
"""

from __future__ import annotations

import reflex as rx

from agentic_wind_farm.interface.web import tokens as tk
from agentic_wind_farm.interface.web.geometry import (
    CURVE_GRIDLINES,
    CURVE_PLOT,
    CURVE_VIEW,
    to_percent,
)
from agentic_wind_farm.interface.web.state import CurveState

_VIEW_W, _VIEW_H = CURVE_VIEW
_LEFT, _RIGHT, _TOP, _BOTTOM = CURVE_PLOT

# Ticks at the ends, the centre and the quarters, matching the design.
_X_TICKS = ((-30.0, "−30°"), (-15.0, "−15°"), (0.0, "0°"), (15.0, "+15°"), (30.0, "+30°"))


def _line(x1: float, y1: float, x2: float, y2: float, colour: str, dash: str = "") -> rx.Component:
    style = {
        "stroke": colour,
        "strokeWidth": "1",
        # Keeps hairlines hairlines: the viewBox is stretched to fit, and without
        # this every rule would be scaled into a smear.
        "vectorEffect": "non-scaling-stroke",
    }
    if dash:
        style["strokeDasharray"] = dash
    return rx.el.svg.line(x1=str(x1), y1=str(y1), x2=str(x2), y2=str(y2), style=style)


def _axis_label(text: rx.Var[str] | str, left: str, top: str, transform: str, colour: str = tk.INK_3) -> rx.Component:
    """Labels are HTML, not SVG text, so they keep the page's tabular figures."""
    return rx.el.span(
        text,
        style={
            "position": "absolute",
            "left": left,
            "top": top,
            "transform": transform,
            "fontFamily": tk.FONT_MONO,
            "fontSize": "9.5px",
            "color": colour,
            "fontVariantNumeric": "tabular-nums",
            "whiteSpace": "nowrap",
        },
    )


def _plot() -> rx.Component:
    return rx.el.svg(
        # Frame.
        _line(_LEFT, _TOP, _LEFT, _BOTTOM, tk.RULE),
        _line(_LEFT, _BOTTOM, _RIGHT, _BOTTOM, tk.RULE),
        *[_line(x, _TOP, x, _BOTTOM, tk.RULE_SOFT) for x in CURVE_GRIDLINES],
        # The aligned baseline. Without it a shallow rise looks like a large one.
        _line(_LEFT, 0, _RIGHT, 0, tk.INK_3, dash="4 4").set(
            y1=CurveState.curve_baseline_y, y2=CurveState.curve_baseline_y
        ),
        # The series.
        rx.el.svg.polyline(
            points=CurveState.curve_points,
            style={
                "fill": "none",
                "stroke": tk.FLOW,
                "strokeWidth": "2",
                "strokeLinejoin": "round",
                "vectorEffect": "non-scaling-stroke",
            },
        ),
        # Optimum and current markers, hidden together when there is no curve.
        rx.el.svg.g(
            rx.el.svg.line(
                x1=CurveState.curve_optimum_x,
                y1=str(_TOP),
                x2=CurveState.curve_optimum_x,
                y2=str(_BOTTOM),
                style={
                    "stroke": tk.SERIES_EXH,
                    "strokeWidth": "1",
                    "strokeDasharray": "3 3",
                    "vectorEffect": "non-scaling-stroke",
                },
            ),
            rx.el.svg.circle(
                cx=CurveState.curve_optimum_x,
                cy=CurveState.curve_optimum_y,
                r="4",
                style={"fill": tk.SERIES_EXH},
            ),
            # The current setting is an outline, not a fill: it marks where you
            # are, while the filled dot marks where you could be.
            rx.el.svg.circle(
                cx=CurveState.curve_current_x,
                cy=CurveState.curve_current_y,
                r="4",
                style={
                    "fill": "none",
                    "stroke": tk.STEER,
                    "strokeWidth": "2",
                    "vectorEffect": "non-scaling-stroke",
                },
            ),
            opacity=CurveState.curve_marker_opacity,
        ),
        view_box=f"0 0 {_VIEW_W:.0f} {_VIEW_H:.0f}",
        preserve_aspect_ratio="none",
        style={
            "position": "absolute",
            "inset": "0",
            "width": "100%",
            "height": "100%",
            "display": "block",
        },
    )


def power_curve() -> rx.Component:
    return rx.el.div(
        rx.el.div(
            rx.el.span(
                "Power vs yaw — ",
                CurveState.curve_title,
                style={
                    "fontFamily": tk.FONT_MONO,
                    "fontSize": "10.5px",
                    "letterSpacing": ".09em",
                    "textTransform": "uppercase",
                    "color": tk.INK_3,
                },
            ),
            rx.el.div(style={"flex": "1"}),
            rx.el.span(
                CurveState.curve_note,
                style={"fontFamily": tk.FONT_MONO, "fontSize": "10px", "color": tk.INK_3},
            ),
            style={
                "display": "flex",
                "alignItems": "baseline",
                "gap": "10px",
                "marginBottom": "6px",
                "flex": "none",
            },
        ),
        rx.el.div(
            _plot(),
            *[
                _axis_label(
                    label,
                    to_percent(_LEFT + (angle + 30.0) / 60.0 * (_RIGHT - _LEFT), _VIEW_W),
                    "89.2%",
                    "translate(-50%,0)",
                )
                for angle, label in _X_TICKS
            ],
            _axis_label(CurveState.curve_power_max, "5.5%", "9.5%", "translate(-100%,-50%)"),
            _axis_label(CurveState.curve_power_min, "5.5%", "79.7%", "translate(-100%,-50%)"),
            # The optimum's caption follows its marker and flips side near the
            # right edge, so it never runs out of the chart.
            rx.el.span(
                CurveState.curve_optimum_label,
                style={
                    "position": "absolute",
                    "left": CurveState.curve_label_position["left"],
                    "top": CurveState.curve_label_position["top"],
                    "transform": CurveState.curve_label_position["transform"],
                    "fontFamily": tk.FONT_MONO,
                    "fontSize": "10px",
                    "color": tk.SERIES_EXH,
                    "fontVariantNumeric": "tabular-nums",
                    "whiteSpace": "nowrap",
                    "opacity": CurveState.curve_marker_opacity,
                },
            ),
            style={"position": "relative", "flex": "1", "minHeight": "120px"},
        ),
        style={
            "background": tk.SURFACE,
            "border": f"1px solid {tk.RULE}",
            "borderRadius": "4px",
            "boxShadow": tk.SHADOW,
            "padding": tk.PAD,
            "flex": "1",
            "minHeight": "170px",
            "display": "flex",
            "flexDirection": "column",
        },
    )
