"""Wind farm wake control experiments built on FLORIS."""

from pathlib import Path

# Resolved relative to the installed package so the scripts work from any
# working directory, not just the project root.
PACKAGE_ROOT = Path(__file__).parent
FLORIS_INPUTS = PACKAGE_ROOT / "floris_inputs"
TWO_TURBINE_INPUT_FILE = FLORIS_INPUTS / "two_turbine.yaml"

__all__ = ["PACKAGE_ROOT", "FLORIS_INPUTS", "TWO_TURBINE_INPUT_FILE"]