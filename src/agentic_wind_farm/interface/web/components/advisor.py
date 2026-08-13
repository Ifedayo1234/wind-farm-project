"""The LLM advisor: what the model recommends, and how good it turned out to be.

This is the panel the project exists for. The README's question -- whether a
language model can give useful wind farm control advice -- becomes a number here:
the share of the achievable gain the model actually captured, measured against the
reference optimum in the card above.

Three things in this panel are deliberate and easy to get wrong by simplifying.

The model's own estimate is shown *next to* the measured figure, labelled as not
measured. A model's confidence in its answer is not evidence about the answer, and
collapsing the two would launder a claim into a result.

The failure states are first-class. An advisor that stalls, has to be corrected, or
gives up is telling you something about its reliability, and those are exactly the
outcomes a live model will not produce on demand -- hence the scaffolding row.

The scorecard names its reference. Capturing 95 per cent of what serial refine
found is a weaker statement than capturing 95 per cent of the exact optimum.
"""

from __future__ import annotations

import reflex as rx

from agentic_wind_farm.interface.web import tokens as tk
from agentic_wind_farm.interface.web.components.ui import (
    card,
    display,
    mono,
    prose,
    stat_grid,
)
from agentic_wind_farm.interface.web.state import AdvisorState, HistoryState

_SECTION_LABEL = {
    "fontFamily": tk.FONT_MONO,
    "fontSize": "10px",
    "letterSpacing": ".08em",
    "textTransform": "uppercase",
    "color": tk.INK_3,
    "margin": "0 0 3px",
}

_BODY = {
    "fontFamily": tk.FONT_BODY,
    "fontSize": "12.5px",
    "lineHeight": "1.55",
    "margin": "0 0 9px",
}


def _header() -> rx.Component:
    return rx.el.div(
        rx.el.span(
            style={
                "width": "8px",
                "height": "8px",
                "borderRadius": "50%",
                "background": tk.SERIES_LLM,
            },
        ),
        mono(
            "LLM advisor",
            "10.5px",
            tk.INK_3,
            letterSpacing=".09em",
            textTransform="uppercase",
        ),
        rx.el.div(style={"flex": "1"}),
        mono(AdvisorState.model_name, "10px", tk.INK_3),
        style={"display": "flex", "alignItems": "center", "gap": "7px", "marginBottom": "10px"},
    )


def _unavailable() -> rx.Component:
    return rx.el.div(
        rx.el.div(
            rx.el.span(
                style={
                    "width": "6px",
                    "height": "6px",
                    "borderRadius": "50%",
                    "background": "currentColor",
                },
            ),
            "advisor unavailable",
            style={
                "display": "inline-flex",
                "alignItems": "center",
                "gap": "6px",
                "fontFamily": tk.FONT_MONO,
                "fontSize": "10.5px",
                "letterSpacing": ".04em",
                "textTransform": "uppercase",
                "color": tk.STAT_CRIT,
                "marginBottom": "6px",
            },
        ),
        rx.el.p(
            "No ",
            rx.el.code(
                "GROQ_API_KEY",
                style={
                    "fontFamily": tk.FONT_MONO,
                    "background": tk.SURFACE,
                    "border": f"1px solid {tk.RULE_SOFT}",
                    "borderRadius": "3px",
                    "padding": "0 4px",
                },
            ),
            " in the environment, so the model cannot be called.",
            style={
                "margin": "0 0 6px",
                "fontFamily": tk.FONT_DISPLAY,
                "fontSize": "11.5px",
                "lineHeight": "1.5",
                "color": tk.INK_2,
            },
        ),
        prose(AdvisorState.unavailable_detail, colour=tk.INK_3),
        style={
            "background": tk.SURFACE_2,
            "border": f"1px solid {tk.RULE}",
            "borderRadius": "3px",
            "padding": "11px 12px",
        },
    )


def _thinking() -> rx.Component:
    """An indeterminate bar, because the wait genuinely has no known duration."""
    return rx.el.div(
        rx.el.div(
            rx.el.div(
                style={
                    "height": "100%",
                    "width": "34%",
                    "background": tk.SERIES_LLM,
                    "animation": "wcw-sweep 1.4s linear infinite",
                },
            ),
            style={
                "height": "3px",
                "background": tk.RULE_SOFT,
                "borderRadius": "2px",
                "overflow": "hidden",
                "marginBottom": "7px",
            },
        ),
        rx.el.div(
            display(AdvisorState.stage_text, "11.5px", tk.INK_2),
            mono(AdvisorState.elapsed_label, "11px", tk.INK_3),
            style={"display": "flex", "alignItems": "baseline", "justifyContent": "space-between"},
        ),
        rx.cond(
            AdvisorState.is_correcting,
            rx.el.p(
                AdvisorState.correction_note,
                style={
                    "margin": "6px 0 0",
                    "fontFamily": tk.FONT_DISPLAY,
                    "fontSize": "11px",
                    "lineHeight": "1.45",
                    "color": tk.INK_3,
                },
            ),
        ),
        style={
            "margin": "-2px 0 10px",
            "background": tk.SURFACE_2,
            "border": f"1px solid {tk.RULE}",
            "borderRadius": "3px",
            "padding": "9px 11px",
        },
    )


def _failed() -> rx.Component:
    return rx.el.div(
        mono(
            "Advisor failed",
            "10px",
            tk.STAT_CRIT,
            letterSpacing=".08em",
            textTransform="uppercase",
        ),
        prose(AdvisorState.failure_text, colour=tk.INK_2),
        style={
            "margin": "-2px 0 10px",
            "background": tk.SURFACE_2,
            "borderLeft": f"3px solid {tk.STAT_CRIT}",
            "borderRadius": "0 3px 3px 0",
            "padding": "9px 11px",
        },
    )


def _scorecard() -> rx.Component:
    return rx.el.div(
        rx.el.p(
            "Scorecard vs ", AdvisorState.scorecard_reference, style=_SECTION_LABEL
        ),
        rx.cond(
            AdvisorState.has_scorecard,
            rx.el.div(
                rx.el.div(
                    mono(
                        AdvisorState.captured_label,
                        "22px",
                        AdvisorState.captured_colour,
                        letterSpacing="-.02em",
                    ),
                    display("of the best gain captured", "11.5px", tk.INK_2),
                    style={
                        "display": "flex",
                        "alignItems": "baseline",
                        "gap": "7px",
                        "marginBottom": "6px",
                    },
                ),
                rx.el.div(
                    rx.el.div(
                        style={
                            "height": "100%",
                            "width": AdvisorState.captured_bar_width,
                            "background": AdvisorState.captured_colour,
                        },
                    ),
                    style={
                        "height": "7px",
                        "background": tk.SURFACE_2,
                        "border": f"1px solid {tk.RULE_SOFT}",
                        "borderRadius": "2px",
                        "overflow": "hidden",
                        "marginBottom": "8px",
                    },
                ),
                stat_grid(("max angle error", AdvisorState.angle_error_label)),
                rx.el.div(
                    mono("beat doing nothing", "11.5px", tk.INK_2),
                    mono(
                        AdvisorState.beat_baseline_label,
                        "11.5px",
                        AdvisorState.beat_baseline_colour,
                        textAlign="right",
                    ),
                    style={
                        "display": "grid",
                        "gridTemplateColumns": "1fr auto",
                        "gap": "5px 10px",
                    },
                ),
            ),
            prose(AdvisorState.no_scorecard_note, colour=tk.INK_3),
        ),
    )


def _result() -> rx.Component:
    return rx.el.div(
        stat_grid(
            ("recommended", AdvisorState.result_angles),
            ("simulated farm power", AdvisorState.result_power),
            ("simulated gain", AdvisorState.result_gain),
            ("round trip", AdvisorState.result_round_trip),
            marginBottom="10px",
        ),
        rx.el.p("Objective", style=_SECTION_LABEL),
        rx.el.p(AdvisorState.result_objective, style={**_BODY, "color": tk.INK_2}),
        rx.el.p("Rationale", style=_SECTION_LABEL),
        rx.el.p(AdvisorState.result_rationale, style={**_BODY, "color": tk.INK, "margin": "0 0 4px"}),
        # The claim, marked as a claim.
        rx.el.p(
            AdvisorState.claim_note,
            style={
                "margin": "0 0 10px",
                "fontFamily": tk.FONT_MONO,
                "fontSize": "10px",
                "lineHeight": "1.4",
                "color": tk.INK_3,
            },
        ),
        _scorecard(),
        rx.el.div(
            rx.el.button(
                "Apply to farm",
                on_click=AdvisorState.apply_recommendation,
                style=_QUIET_BUTTON,
            ),
            # Keeping a run from here records the recommendation *and* its
            # scorecard, which is the pair worth comparing later.
            rx.el.button(
                "Keep this run",
                on_click=HistoryState.keep_run,
                style=_QUIET_BUTTON,
            ),
            style={"display": "flex", "gap": "6px", "marginTop": "10px"},
        ),
        style={
            "borderTop": f"1px solid {tk.RULE_SOFT}",
            "paddingTop": "9px",
            # Bounded so a long rationale cannot push the rail off the screen.
            "maxHeight": "352px",
            "overflowY": "auto",
            "overscrollBehavior": "contain",
        },
    )


_QUIET_BUTTON = {
    "flex": "1",
    "border": f"1px solid {tk.RULE}",
    "background": tk.SURFACE_2,
    "color": tk.INK_2,
    "borderRadius": "3px",
    "padding": "5px 0",
    "fontFamily": tk.FONT_DISPLAY,
    "fontSize": "11.5px",
}


def _force_row() -> rx.Component:
    """Labelled as scaffolding, because it is.

    Without it, "correcting" shows up about a quarter of the time and "failed"
    essentially never, so three of the six states would be undesignable.
    """
    return rx.el.div(
        rx.el.p(
            "Prototype scaffolding · force outcome",
            style={**_SECTION_LABEL, "fontSize": "9.5px", "margin": "0 0 5px"},
        ),
        rx.el.div(
            rx.foreach(AdvisorState.force_options, _force_button),
            style={"display": "flex", "flexWrap": "wrap", "gap": "4px"},
        ),
        style={
            "marginTop": "11px",
            "paddingTop": "8px",
            "borderTop": f"1px dashed {tk.RULE}",
        },
    )


def _force_button(option: rx.Var) -> rx.Component:
    return rx.el.button(
        option["label"],
        on_click=AdvisorState.force_outcome(option["value"]),
        style={
            "border": f"1px solid {option['border']}",
            "background": option["background"],
            "color": option["colour"],
            "borderRadius": "3px",
            "padding": "2px 7px",
            "fontFamily": tk.FONT_MONO,
            "fontSize": "10px",
        },
    )


def advisor() -> rx.Component:
    return card(
        _header(),
        rx.cond(
            AdvisorState.is_unavailable,
            _unavailable(),
            rx.el.div(
                rx.el.div(
                    rx.el.button(
                        AdvisorState.ask_label,
                        on_click=AdvisorState.ask_advisor,
                        disabled=AdvisorState.is_busy,
                        style={
                            "flex": "1",
                            "border": f"1px solid {tk.SERIES_LLM}",
                            "background": rx.cond(
                                AdvisorState.is_busy,
                                tk.SURFACE_2,
                                f"color-mix(in srgb, {tk.SERIES_LLM} 12%, {tk.SURFACE})",
                            ),
                            "color": tk.SERIES_LLM,
                            "borderRadius": "3px",
                            "padding": "6px 0",
                            "fontFamily": tk.FONT_DISPLAY,
                            "fontSize": "12px",
                            "fontWeight": "600",
                            "opacity": rx.cond(AdvisorState.is_busy, "0.6", "1"),
                        },
                    ),
                    rx.el.button(
                        "Cancel",
                        on_click=AdvisorState.cancel_request,
                        style={
                            "display": rx.cond(AdvisorState.is_busy, "block", "none"),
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
                rx.cond(AdvisorState.is_busy, _thinking()),
                rx.cond(AdvisorState.has_failed, _failed()),
                rx.cond(AdvisorState.has_recommendation, _result()),
            ),
        ),
        _force_row(),
    )
