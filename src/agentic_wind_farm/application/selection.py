"""Choosing between yaw settings that are equally good.

Ties are not hypothetical. With a downstream rotor dead in line the wake deficit
is even in yaw, so plus and minus thirty degrees produce identical farm power to
the last bit. ``max()`` then answers "whichever came first in the list", which is
not a policy -- it flips on unrelated changes, and it made the exhaustive search
and serial refine report mirror-image angles for the same farm.

Lives in the application layer because more than one searcher needs it, and they
must agree: a scorecard comparing an advisor's angles against a reference is
meaningless if the two references disagree about the sign.
"""

from __future__ import annotations

from collections.abc import Sequence

TIE_TOLERANCE_W = 1.0
"""A watt. Below this, two settings are the same answer, not two answers."""


def best_candidate(
    powers: Sequence[float],
    angles: Sequence[Sequence[float]],
    tolerance_w: float = TIE_TOLERANCE_W,
) -> int:
    """Index of the best candidate, breaking ties towards the gentler setting.

    Among candidates within ``tolerance_w`` of the best power, prefer the one
    asking least of the machines -- smallest total yaw magnitude -- and settle any
    remainder towards positive angles so the result is deterministic.

    Equal power for less structural load is not a coin toss; it is better.

    Args:
        powers: farm power per candidate, in watts.
        angles: the yaw angles of each candidate, parallel to ``powers``.
        tolerance_w: how close counts as equal.

    Raises:
        ValueError: if there are no candidates.
    """
    if not powers:
        raise ValueError("no candidates to choose between")

    best_power = max(powers)
    contenders = [i for i, power in enumerate(powers) if best_power - power <= tolerance_w]
    return min(
        contenders,
        key=lambda i: (
            sum(abs(angle) for angle in angles[i]),
            [-angle for angle in angles[i]],
        ),
    )


def best_of(
    powers: Sequence[float], settings: Sequence[Sequence[float]]
) -> tuple[float, tuple[float, ...]]:
    """The winning power and angles, for callers that do not want the index."""
    index = best_candidate(powers, settings)
    return powers[index], tuple(settings[index])
