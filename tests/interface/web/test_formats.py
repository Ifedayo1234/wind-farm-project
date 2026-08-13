"""Number formatting. Small, but every figure on screen goes through it.

The subtle cases are the reason this has its own file: the typographic minus, and
what a negative zero should look like.
"""

from __future__ import annotations

import pytest

from agentic_wind_farm.interface.web import formats as fmt


def test_negatives_use_the_typographic_minus_not_a_hyphen() -> None:
    """A hyphen is narrower than a digit and breaks tabular alignment.

    It also reads as a dash at the 10-11 px the design uses for these figures.
    """
    assert fmt.sgn3(-0.071) == "−0.071"
    assert "-" not in fmt.sgn3(-0.071)
    assert fmt.MINUS_SIGN == "−"


def test_a_change_always_carries_a_sign_so_gains_and_losses_align() -> None:
    assert fmt.sgn2(3.37) == "+3.37"
    assert fmt.sgn2(-3.37) == "−3.37"
    assert len(fmt.sgn2(3.37)) == len(fmt.sgn2(-3.37))


def test_a_negative_zero_reads_as_positive() -> None:
    """A change too small to show should not appear to have a direction.

    Floating point arithmetic produces -0.0 readily; rendering it as "−0.000"
    would imply the farm lost power when nothing happened.
    """
    assert fmt.sgn3(-0.0) == "+0.000"
    assert fmt.sgn3(0.0) == "+0.000"


def test_a_value_that_rounds_to_zero_still_shows_its_true_sign() -> None:
    """Only exact zero is neutral; the summary decides "unchanged" separately."""
    assert fmt.sgn3(-0.0001) == "−0.000"


def test_megawatts_use_three_decimals() -> None:
    """The reference case differs from the optimum by 0.071 MW, so two decimals
    would round away most of the result this instrument exists to measure."""
    assert fmt.megawatts(2.1094) == "2.109 MW"
    assert fmt.f3(0.0709) == "0.071"


def test_angles_are_signed_to_one_decimal_with_a_degree_sign() -> None:
    assert fmt.degrees(30.0) == "+30.0°"
    assert fmt.degrees(-7.5) == "−7.5°"
    assert fmt.degrees(0.0) == "+0.0°"


def test_a_fraction_becomes_a_percentage() -> None:
    assert fmt.percent(0.7976) == "79.8%"
    assert fmt.percent(0.399) == "39.9%"


def test_a_percentage_change_keeps_its_sign_and_symbol() -> None:
    assert fmt.signed_percent(3.367) == "+3.37%"
    assert fmt.signed_percent(-1.2) == "−1.20%"


def test_candidate_counts_are_thousands_separated() -> None:
    """226,981 is 61 cubed, and unreadable without separators."""
    assert fmt.count(226_981) == "226,981"
    assert fmt.count(0) == "0"


@pytest.mark.parametrize("places", [0, 1, 2, 3])
def test_fixed_never_omits_trailing_zeroes(places: int) -> None:
    """Columns of tabular figures must not change width between rows."""
    assert len(fmt.fixed(1.0, places)) == len(fmt.fixed(1.999, places))


@pytest.mark.parametrize(
    ("bearing", "expected"),
    [
        (0.0, "north"),
        (22.4, "north"),
        (22.6, "north-east"),
        (90.0, "east"),
        (270.0, "west"),
        (337.6, "north"),
        (360.0, "north"),
        (450.0, "east"),
        (-90.0, "west"),
    ],
)
def test_a_bearing_maps_to_the_nearest_compass_point(
    bearing: float, expected: str
) -> None:
    """Including the wrap at 360, which is where an off-by-one would hide."""
    assert fmt.cardinal(bearing) == expected
