"""Small shared building blocks, so the panels stay declarative.

Everything here is presentation only. No panel in this package does arithmetic:
the numbers arrive already formatted from a state var, which is what keeps the
part that cannot be tested without a browser down to "does this string land in
the right box".

Built from ``rx.el.*`` primitives rather than Radix components on purpose. The
design specifies every colour, border, radius and font itself, and a Radix
button would bring its own theme scale to argue with those tokens.
"""

from __future__ import annotations

import reflex as rx

from agentic_wind_farm.interface.web import tokens as tk


def card(*children: rx.Component, **style: str) -> rx.Component:
    """A panel: white surface, hairline border, the design's soft shadow."""
    return rx.el.div(
        *children,
        style={
            "background": tk.SURFACE,
            "border": f"1px solid {tk.RULE}",
            "borderRadius": "4px",
            "boxShadow": tk.SHADOW,
            "padding": tk.PAD,
            **style,
        },
    )


def panel_label(text: str, margin_bottom: str = "10px", colour: str = tk.INK_3) -> rx.Component:
    """The small caps heading every card carries."""
    return rx.el.p(
        text,
        style={
            "fontFamily": tk.FONT_MONO,
            "fontSize": "10.5px",
            "letterSpacing": ".09em",
            "textTransform": "uppercase",
            "color": colour,
            "margin": f"0 0 {margin_bottom}",
        },
    )


def mono(
    text: rx.Var[str] | str,
    size: str = "11px",
    colour: str = tk.INK_2,
    **style: str,
) -> rx.Component:
    """Monospaced, tabular figures. Used for every number on screen."""
    return rx.el.span(
        text,
        style={
            "fontFamily": tk.FONT_MONO,
            "fontSize": size,
            "color": colour,
            "fontVariantNumeric": "tabular-nums",
            **style,
        },
    )


def display(
    text: rx.Var[str] | str,
    size: str = "12px",
    colour: str = tk.INK_2,
    weight: str = "400",
    **style: str,
) -> rx.Component:
    """The sans face, for labels and short prose."""
    return rx.el.span(
        text,
        style={
            "fontFamily": tk.FONT_DISPLAY,
            "fontSize": size,
            "color": colour,
            "fontWeight": weight,
            **style,
        },
    )


def prose(text: rx.Var[str] | str, size: str = "11.5px", colour: str = tk.INK_2) -> rx.Component:
    """A sentence or two of explanation, as the design's callouts use."""
    return rx.el.p(
        text,
        style={
            "fontFamily": tk.FONT_DISPLAY,
            "fontSize": size,
            "lineHeight": "1.5",
            "color": colour,
            "margin": "0",
        },
    )


def stat_grid(*rows: tuple[str, rx.Var[str] | str], **style: str) -> rx.Component:
    """A label-and-value list, right-aligned values, as used in every panel."""
    children: list[rx.Component] = []
    for label, value in rows:
        children.append(mono(label, "11.5px", tk.INK_2))
        children.append(mono(value, "11.5px", tk.INK, textAlign="right"))
    return rx.el.div(
        *children,
        style={
            "display": "grid",
            "gridTemplateColumns": "1fr auto",
            "gap": "5px 10px",
            **style,
        },
    )


def callout(
    *children: rx.Component,
    accent: str = tk.FLOW,
    background: str = tk.FLOW_WASH,
    **style: str,
) -> rx.Component:
    """A bordered aside. The accent carries the meaning, not the wording."""
    return rx.el.div(
        *children,
        style={
            "background": background,
            "borderLeft": f"3px solid {accent}",
            "borderRadius": "0 3px 3px 0",
            "padding": "9px 11px",
            **style,
        },
    )


def labelled_value(
    label: str,
    value: rx.Var[str] | str,
    value_size: str = "12.5px",
    value_colour: str = tk.INK,
    margin_bottom: str = "2px",
) -> rx.Component:
    """A control's name on the left, its current value on the right."""
    return rx.el.div(
        display(label, "12px", tk.INK_2),
        mono(value, value_size, value_colour),
        style={
            "display": "flex",
            "justifyContent": "space-between",
            "alignItems": "baseline",
            "marginBottom": margin_bottom,
        },
    )


def slider(
    *,
    key: rx.Var[str] | str,
    default_value: rx.Var,
    minimum: str,
    maximum: str,
    step: str,
    on_change,
    stop_key_propagation: bool = False,
    **style: str,
) -> rx.Component:
    """A range input, deliberately *uncontrolled*.

    Binding ``value`` to state would put a websocket round trip between the
    cursor and the thumb, and the thumb visibly snaps backwards mid-drag.
    Uncontrolled inputs do not follow state, so ``key`` carries an epoch counter
    that changes when a preset or a button moves the value: React then remounts
    the input and it picks the new value up.

    ``on_change`` is fired twice by design -- throttled for a live readout, and
    debounced so the final value always lands. Throttling alone is leading-edge
    with no trailing call, so the last pixel of a drag would be dropped;
    debouncing alone leaves the number frozen while dragging.
    """
    props: dict = {}
    if stop_key_propagation:
        # Otherwise a focused slider is nudged twice by an arrow key: once by the
        # browser, once by the window-level shortcut.
        props["on_key_down"] = rx.stop_propagation

    return rx.el.input(
        type="range",
        min=minimum,
        max=maximum,
        step=step,
        default_value=default_value,
        key=key,
        on_change=[on_change.throttle(50), on_change.debounce(120)],
        style={"width": "100%", **style},
        **props,
    )


def ghost_button(
    label: rx.Var[str] | str,
    on_click,
    colour: str = tk.INK_2,
    **style: str,
) -> rx.Component:
    """The design's default button: quiet, bordered, no fill."""
    return rx.el.button(
        label,
        on_click=on_click,
        style={
            "border": f"1px solid {tk.RULE}",
            "background": tk.SURFACE_2,
            "color": colour,
            "borderRadius": "3px",
            "padding": "4px 9px",
            "fontFamily": tk.FONT_DISPLAY,
            "fontSize": "11px",
            **style,
        },
    )
