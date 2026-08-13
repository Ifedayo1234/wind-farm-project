"""Python wrappers for the client-side interaction components.

Both components live in one ``.jsx`` file and share its wake model, so they are
declared here against the same ``library`` path with different tags.

The contract in both directions is deliberately narrow: values in as props,
committed state out as a single event on release. Nothing streams per frame.
"""

from __future__ import annotations

from typing import Any

import reflex as rx

# rx.asset copies the source into the compiled frontend and returns its path
# there; "$/public" + that path is the specifier Reflex resolves. The bundler
# transforms the JSX.
_canvas_path = rx.asset("./wake_canvas.jsx", shared=True)
_LIBRARY = f"$/public{_canvas_path}"

# The component imports the wake model as "./wake_model.js", so that file has to
# be copied next to it. Registering it here is what puts it there; without this
# the bundle fails to resolve the import.
_model_path = rx.asset("./wake_model.js", shared=True)


class WindDial(rx.Component):
    """A draggable compass needle for the wind direction.

    The needle tracks the pointer locally and reports once, on release. Dragging
    a compass is the same problem as dragging anything else: at 20 events a
    second over a websocket it stutters, and at 60 it floods.
    """

    library = _LIBRARY
    tag = "WindDial"

    wind_direction: rx.Var[float]

    on_commit: rx.EventHandler[rx.event.passthrough_event_spec(float)]


class WakeCanvas(rx.Component):
    """The layout canvas: wake field, turbine marks, place and drag.

    Painting and pointer handling are local, so a drag runs at the browser's
    frame rate rather than the websocket's. Per-turbine power and loss are passed
    *in*, already formatted, so no figure the user reads is computed here.

    Three narrow events go back rather than one "here is the new world": placing
    and moving are different intentions, and a drag moves exactly one machine, so
    Python is never handed a list to diff.
    """

    library = _LIBRARY
    tag = "WakeCanvas"

    turbines: rx.Var[list[dict[str, Any]]]
    wind_speed: rx.Var[float]
    wind_direction: rx.Var[float]
    turbulence_intensity: rx.Var[float]
    selected_id: rx.Var[int]
    show_labels: rx.Var[bool]
    at_capacity: rx.Var[bool]
    colour_mode: rx.Var[str]

    on_place: rx.EventHandler[rx.event.passthrough_event_spec(dict[str, float])]
    """Empty space was clicked. Carries world metres; Python assigns the id."""

    on_move: rx.EventHandler[rx.event.passthrough_event_spec(dict[str, float])]
    """A drag finished. Carries ``{id, x, y}`` -- never fired mid-drag."""

    on_select: rx.EventHandler[rx.event.passthrough_event_spec(int)]


wind_dial = WindDial.create
wake_canvas = WakeCanvas.create
