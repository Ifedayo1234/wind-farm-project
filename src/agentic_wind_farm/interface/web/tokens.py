"""The design's CSS custom properties, as Python constants.

Components reference these rather than writing ``"var(--ink-2)"`` inline, so a
typo is an ImportError instead of a silently transparent colour. The values live
in ``assets/wcw.css``; this module only names them.
"""

from __future__ import annotations

from typing import Final

# Surfaces and ink.
GROUND: Final = "var(--ground)"
SURFACE: Final = "var(--surface)"
SURFACE_2: Final = "var(--surface-2)"
INK: Final = "var(--ink)"
INK_2: Final = "var(--ink-2)"
INK_3: Final = "var(--ink-3)"
RULE: Final = "var(--rule)"
RULE_SOFT: Final = "var(--rule-soft)"

# The two semantic accents: flow is what the wind does, steer is what we do to it.
FLOW: Final = "var(--flow)"
STEER: Final = "var(--steer)"
FLOW_WASH: Final = "var(--flow-wash)"
STEER_WASH: Final = "var(--steer-wash)"

# Advisor series, kept distinct so runs stay comparable across screens.
SERIES_LLM: Final = "var(--series-llm)"
SERIES_SR: Final = "var(--series-sr)"
SERIES_EXH: Final = "var(--series-exh)"

# Status.
STAT_GOOD: Final = "var(--stat-good)"
STAT_WARN: Final = "var(--stat-warn)"
STAT_CRIT: Final = "var(--stat-crit)"

# Sequential ramp for wake deficit, light to dark.
SEQ_100: Final = "var(--seq-100)"
SEQ_250: Final = "var(--seq-250)"
SEQ_400: Final = "var(--seq-400)"
SEQ_550: Final = "var(--seq-550)"
SEQ_700: Final = "var(--seq-700)"

# Type.
FONT_DISPLAY: Final = "var(--font-display)"
FONT_BODY: Final = "var(--font-body)"
FONT_MONO: Final = "var(--font-mono)"

SHADOW: Final = "var(--shadow)"
PAD: Final = "var(--pad)"
