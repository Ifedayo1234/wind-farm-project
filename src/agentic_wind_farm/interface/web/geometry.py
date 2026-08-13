"""Mapping data onto SVG coordinates.

The charts are hand-drawn SVG rather than a plotting library, because the design
specifies every rule, dash and marker and a library would have to be argued out
of its own defaults. That leaves the arithmetic to us, so it lives here: pure
functions, no Reflex, fully tested.

The one thing worth stating twice: the y axis is *inverted*. SVG y grows
downwards, power grows upwards, and every sign error in a chart traces back to
forgetting that. :class:`Axis` handles it by simply taking ``start`` below
``end``, so there is no special case anywhere else.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Axis:
    """A linear map from data units onto one viewBox dimension.

    ``lo``/``hi`` are in data units, ``start``/``end`` in viewBox units. For a
    vertical axis pass ``start`` as the *bottom* coordinate and ``end`` as the
    top, which is how the inversion is expressed.
    """

    lo: float
    hi: float
    start: float
    end: float

    def __post_init__(self) -> None:
        if self.hi == self.lo:
            raise ValueError("axis needs a non-zero data range")

    def to_view(self, value: float) -> float:
        fraction = (value - self.lo) / (self.hi - self.lo)
        return self.start + fraction * (self.end - self.start)

    def to_data(self, view: float) -> float:
        fraction = (view - self.start) / (self.end - self.start)
        return self.lo + fraction * (self.hi - self.lo)

    def ticks(self, count: int) -> list[float]:
        """``count`` evenly spaced data values, inclusive of both bounds."""
        if count < 2:
            raise ValueError("need at least two ticks")
        step = (self.hi - self.lo) / (count - 1)
        return [self.lo + i * step for i in range(count)]


def pad_range(
    lo: float, hi: float, fraction: float = 0.12, minimum_span: float = 0.01
) -> tuple[float, float]:
    """Widen a data range so the extremes are not drawn on the frame.

    ``minimum_span`` covers the degenerate case: a farm where yawing changes
    nothing produces a flat series, and without a floor the axis would collapse
    and every point would land on one pixel.
    """
    if hi - lo < minimum_span:
        hi = lo + minimum_span
    padding = (hi - lo) * fraction
    return lo - padding, hi + padding


def polyline_points(points: Iterable[tuple[float, float]]) -> str:
    """Format an SVG ``points`` attribute.

    One decimal place: the viewBox is a few hundred units wide, so more is bytes
    on the wire that cannot affect a pixel.
    """
    return " ".join(f"{x:.1f},{y:.1f}" for x, y in points)


def to_percent(view: float, extent: float) -> str:
    """A viewBox coordinate as a percentage, for positioning an HTML overlay.

    Axis labels are HTML rather than SVG ``<text>`` so they inherit the page's
    font stack and tabular figures. That means positioning them in the *element's*
    coordinates, not the viewBox's.
    """
    return f"{view / extent * 100.0:.2f}%"


# --------------------------------------------------------------------------
# The power-vs-yaw chart
# --------------------------------------------------------------------------

CURVE_VIEW = (640.0, 148.0)
CURVE_PLOT = (40.0, 620.0, 14.0, 118.0)
"""left, right, top, bottom of the plotting area within the viewBox."""

CURVE_GRIDLINES = (185.0, 330.0, 475.0)
"""Vertical rules at -15, 0 and +15 degrees, matching the design."""


def curve_axes(
    yaw_min: float, yaw_max: float, power_lo: float, power_hi: float
) -> tuple[Axis, Axis]:
    """The two axes of the power-vs-yaw chart, y already inverted."""
    left, right, top, bottom = CURVE_PLOT
    return (
        Axis(lo=yaw_min, hi=yaw_max, start=left, end=right),
        Axis(lo=power_lo, hi=power_hi, start=bottom, end=top),
    )


def label_placement(view_x: float, view_y: float) -> tuple[str, str, str]:
    """Where to put the optimum's caption so it stays inside the chart.

    Past the midpoint the label flips to the left of its marker, and it is never
    allowed above the plot's top edge. Returns ``(left, top, transform)`` as CSS.
    """
    view_w, view_h = CURVE_VIEW
    _, _, top, _ = CURVE_PLOT
    flip = view_x > view_w * 0.78
    anchor_x = view_x - 8.0 if flip else view_x + 8.0
    anchor_y = max(top + 8.0, view_y - 11.0)
    transform = "translate(-100%,-50%)" if flip else "translate(0,-50%)"
    return to_percent(anchor_x, view_w), to_percent(anchor_y, view_h), transform


# --------------------------------------------------------------------------
# The sweep chart
# --------------------------------------------------------------------------

SWEEP_VIEW = (960.0, 282.0)
SWEEP_PLOT = (52.0, 944.0, 16.0, 262.0)


def sweep_axes(
    condition_lo: float, condition_hi: float, gain_lo: float, gain_hi: float
) -> tuple[Axis, Axis]:
    left, right, top, bottom = SWEEP_PLOT
    return (
        Axis(lo=condition_lo, hi=condition_hi, start=left, end=right),
        Axis(lo=gain_lo, hi=gain_hi, start=bottom, end=top),
    )


def series_within(values: Sequence[float], *, include_zero: bool = True) -> tuple[float, float]:
    """The data range a set of series spans, optionally forced to include zero.

    The sweep chart's zero line is the aligned baseline, so it has to be on the
    chart even when every advisor beat it -- otherwise "gain over baseline" is
    drawn without the baseline.
    """
    pool = list(values) + ([0.0] if include_zero else [])
    if not pool:
        return 0.0, 1.0
    return min(pool), max(pool)
