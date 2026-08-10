"""Yaw limits: candidate generation, clamping and bound detection."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from agentic_wind_farm.domain.constraints import YawConstraints


def test_candidates_span_the_range_inclusively():
    constraints = YawConstraints(min_deg=-30.0, max_deg=30.0, step_deg=1.0)
    candidates = constraints.candidates()

    assert len(candidates) == 61
    assert candidates[0] == -30.0
    assert candidates[-1] == 30.0
    assert 0.0 in candidates


def test_upper_bound_is_evaluated_even_when_the_step_does_not_divide_evenly():
    constraints = YawConstraints(min_deg=-10.0, max_deg=5.0, step_deg=4.0)
    candidates = constraints.candidates()

    assert candidates[0] == -10.0
    assert candidates[-1] == 5.0, "the upper limit must always be tried"


def test_clamp_pulls_angles_inside_the_range():
    constraints = YawConstraints(min_deg=-25.0, max_deg=25.0)

    assert constraints.clamp(80.0) == 25.0
    assert constraints.clamp(-80.0) == -25.0
    assert constraints.clamp(10.0) == 10.0


@pytest.mark.parametrize(
    ("angle", "expected"),
    [(-30.0, True), (30.0, True), (29.9, False), (0.0, False)],
)
def test_is_at_bound(angle: float, expected: bool):
    assert YawConstraints().is_at_bound(angle) is expected


def test_inverted_range_is_rejected():
    with pytest.raises(ValidationError):
        YawConstraints(min_deg=30.0, max_deg=-30.0)
