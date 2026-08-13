"""Number formatting, matching the design's conventions exactly.

Every figure on screen is formatted here rather than in a component, so the
components contain no arithmetic and these rules can be tested.

Two conventions are deliberate. Negative numbers use the typographic minus sign
U+2212 rather than a hyphen, because at the sizes the design uses a hyphen reads
as a dash and misaligns in a tabular-numerals column. And a leading sign is
always shown for anything that is a *change*, so a gain and a loss are the same
width.
"""

from __future__ import annotations

MINUS_SIGN = "−"
"""U+2212. Not a hyphen: it matches the digit width of tabular numerals."""

DEGREE_SIGN = "°"


def fixed(value: float, places: int) -> str:
    """Format to a fixed number of decimal places, with no sign for positives."""
    return f"{value:.{places}f}"


def f1(value: float) -> str:
    return fixed(value, 1)


def f2(value: float) -> str:
    return fixed(value, 2)


def f3(value: float) -> str:
    """Three decimals: the resolution the design uses for megawatts."""
    return fixed(value, 3)


def signed(value: float, places: int) -> str:
    """Always show a sign, using U+2212 for negatives.

    Note that ``-0.0 >= 0`` is true in Python, so a negative zero reads as
    ``+0.000`` rather than ``-0.000``. That is what we want: a change too small
    to show should not appear to have a direction.
    """
    sign = "+" if value >= 0 else MINUS_SIGN
    return f"{sign}{abs(value):.{places}f}"


def sgn1(value: float) -> str:
    return signed(value, 1)


def sgn2(value: float) -> str:
    return signed(value, 2)


def sgn3(value: float) -> str:
    return signed(value, 3)


def degrees(value: float) -> str:
    """A yaw angle: always signed, one decimal, with a degree sign."""
    return f"{sgn1(value)}{DEGREE_SIGN}"


def percent(fraction: float, places: int = 1) -> str:
    """A fraction rendered as a percentage, unsigned."""
    return f"{fixed(fraction * 100.0, places)}%"


def signed_percent(value_percent: float, places: int = 2) -> str:
    """A percentage that is already a percentage, shown as a change."""
    return f"{signed(value_percent, places)}%"


def megawatts(value_mw: float) -> str:
    return f"{f3(value_mw)} MW"


def count(value: int) -> str:
    """Thousands-separated, for candidate counts in the hundreds of thousands."""
    return f"{value:,}"


_CARDINALS = (
    "north",
    "north-east",
    "east",
    "south-east",
    "south",
    "south-west",
    "west",
    "north-west",
)


def cardinal(bearing_deg: float) -> str:
    """The nearest of the eight compass points, spelled out.

    The design pairs this with the numeric bearing because "270°" is a fact and
    "from the west" is the thing you can picture. Both are shown; neither
    replaces the other.
    """
    index = round((bearing_deg % 360.0) / 45.0) % 8
    return _CARDINALS[index]
