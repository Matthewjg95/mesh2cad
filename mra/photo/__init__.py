"""Photo evidence: a primitive map that a person corrects before any CAD.

First part of the ShadowScan experiment (issue #1). See ``docs/PHOTO_MAP.md``.
"""

from mra.photo.evidence import (
    MEANINGS,
    SCHEMA_VERSION,
    EvidenceMap,
    Region,
    build_map,
)
from mra.photo.hypotheses import map_to_intent
from mra.photo.overlay import draw_overlay

__all__ = [
    "MEANINGS",
    "SCHEMA_VERSION",
    "EvidenceMap",
    "Region",
    "build_map",
    "draw_overlay",
    "map_to_intent",
]
