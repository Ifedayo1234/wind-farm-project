"""The wake deficit exists twice, in Python and in JavaScript. This keeps them equal.

The canvas paints its own wake field, at frame rate, during a drag. That is only
possible if the browser can evaluate the deficit itself, so the model is
duplicated in ``wake_model.js``. It is kept a plain ES module, not part of the
component, precisely so this test can import the shipped code directly.

The duplication is bounded by design -- no figure the user reads is computed in
the browser, so drift could only ever mis-shade the picture, never corrupt a
result. This test closes the remaining gap by running the JavaScript through node
and comparing it with the Python, point for point.

Skipped when node is unavailable, since it is a development convenience rather
than something CI should hard-depend on.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from agentic_wind_farm.infrastructure.analytic_simulator import (
    flow_unit_vectors,
    single_wake_deficit,
)

_MODEL = (
    Path(__file__).parents[3]
    / "src"
    / "agentic_wind_farm"
    / "interface"
    / "web"
    / "wake_model.js"
)

pytestmark = pytest.mark.skipif(
    shutil.which("node") is None, reason="node is needed to run the JavaScript half"
)

# A grid that covers the cases the shapes differ in: near wake and far wake,
# on the centreline and out in the tails, both yaw directions, and the low and
# high turbulence ends of the slider.
_DOWNSTREAM_M = [-200.0, 0.0, 25.0, 126.0, 500.0, 1200.0, 3000.0]
_CROSSWIND_M = [-400.0, -126.0, -40.0, 0.0, 40.0, 126.0, 400.0]
_YAW_DEG = [-30.0, -12.5, 0.0, 7.5, 25.0, 30.0]
_TURBULENCE = [0.001, 0.06, 0.18, 0.4]


def _run_javascript(cases: list[dict[str, float]]) -> list[float]:
    """Import the real component module in node and call its deficit function.

    Importing the actual file, rather than a copy of the maths, is the whole
    point: a test against a transcription would pass while the shipped code drifted.
    """
    # Cases go in over stdin rather than argv: argv indexing shifts under -e.
    script = f"""
    import {{ singleWakeDeficit, flowVectors }} from {json.dumps(_MODEL.as_uri())};
    let raw = "";
    process.stdin.on("data", (chunk) => {{ raw += chunk; }});
    process.stdin.on("end", () => {{
        const cases = JSON.parse(raw);
        process.stdout.write(JSON.stringify({{
            deficits: cases.map((c) =>
                singleWakeDeficit(c.downstream, c.crosswind, c.yaw, c.ti)
            ),
            vectors: flowVectors(270),
        }}));
    }});
    """
    result = subprocess.run(
        ["node", "--input-type=module", "-e", script],
        input=json.dumps(cases),
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    if result.returncode != 0:
        pytest.fail(f"node failed:\n{result.stderr}")
    return json.loads(result.stdout)


@pytest.fixture(scope="module")
def javascript_results() -> dict:
    cases = [
        {"downstream": down, "crosswind": cross, "yaw": yaw, "ti": ti}
        for down in _DOWNSTREAM_M
        for cross in _CROSSWIND_M
        for yaw in _YAW_DEG
        for ti in _TURBULENCE
    ]
    return {"cases": cases, **_run_javascript(cases)}


def test_the_javascript_deficit_matches_the_python_one(javascript_results: dict) -> None:
    """Point for point, to well below anything visible."""
    mismatches = []
    for case, from_js in zip(
        javascript_results["cases"], javascript_results["deficits"], strict=True
    ):
        from_python = float(
            single_wake_deficit(
                np.array(case["downstream"]),
                np.array(case["crosswind"]),
                np.array(case["yaw"]),
                case["ti"],
            )
        )
        if abs(from_python - from_js) > 1e-9:
            mismatches.append((case, from_python, from_js))

    assert not mismatches, f"{len(mismatches)} of {len(javascript_results['cases'])} disagree: {mismatches[:3]}"


def test_both_halves_agree_on_which_way_the_wind_blows(javascript_results: dict) -> None:
    """The flow vectors decide which turbine is downstream of which.

    A sign disagreement here would draw the wake pointing the wrong way while
    every number stayed correct, which is the most confusing failure available.
    """
    down_x, down_y, cross_x, cross_y = flow_unit_vectors(270.0)
    (js_down, js_cross) = javascript_results["vectors"]

    assert js_down == pytest.approx([down_x, down_y], abs=1e-12)
    assert js_cross == pytest.approx([cross_x, cross_y], abs=1e-12)


def test_the_deficit_is_capped_in_both_halves(javascript_results: dict) -> None:
    assert all(0.0 <= value <= 0.95 for value in javascript_results["deficits"])


def test_nothing_upstream_of_a_rotor_is_in_its_wake(javascript_results: dict) -> None:
    """The guard has to be in both, or the canvas paints a wake pointing upwind."""
    upstream = [
        value
        for case, value in zip(
            javascript_results["cases"], javascript_results["deficits"], strict=True
        )
        if case["downstream"] <= 0.2 * 126.0
    ]

    assert upstream
    assert all(value == 0.0 for value in upstream)
