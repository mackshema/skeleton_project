"""Colour, font, and thickness constants for the bone overlay.

All rendering code should reference these constants rather than hardcoding
colour or size values (design doc section 12), so the whole overlay's look
can be retuned from one place without touching drawing logic.
"""
from __future__ import annotations

# Bones render near-opaque with a crisp dark outline (see BONE_OUTLINE_*
# below) -- textbook anatomical plates use this combination (flat ivory
# fill, dark ink line) specifically because it stays legible over any
# background: skin, clothing, hair, or the X-ray plate.
BONE_ALPHA = 0.97

# One of design doc section 8's six focus regions per key (Skull, Spine,
# Thorax, Upper limb, Pelvis, Lower limb) so region-focus highlighting and
# per-region colour coding line up with the same vocabulary. Kept close in
# value to each other (real bone doesn't vary much in colour) -- regions
# are told apart by their outline/labels, not a rainbow palette.
_GROUP_COLORS: dict[str, tuple[float, float, float]] = {
    "Upper limb": (0.96, 0.94, 0.88),
    "Lower limb": (0.95, 0.92, 0.85),
    "Spine": (0.97, 0.95, 0.90),
    "Thorax": (0.98, 0.96, 0.92),
    "Pelvis": (0.96, 0.93, 0.86),
    "Skull": (0.99, 0.98, 0.95),
}
DEFAULT_BONE_COLOR = (0.96, 0.94, 0.87)

# Dark ink-line outline stroked around every bone shape -- this is what
# keeps a bone readable against a similarly-light background (pale skin,
# a white shirt) where the fill colour alone would blend in.
BONE_OUTLINE_COLOR = (0.10, 0.08, 0.06)
BONE_OUTLINE_ALPHA = 0.88
BONE_OUTLINE_WIDTH_RATIO = 0.05  # fraction of the bone's own thickness/size
BONE_OUTLINE_MIN_WIDTH = 1.3
BONE_OUTLINE_MAX_WIDTH = 4.0

FOCUS_REGIONS: tuple[str, ...] = ("Skull", "Spine", "Thorax", "Upper limb", "Pelvis", "Lower limb")
DIMMED_ALPHA = 0.15


def bone_color(group: str) -> tuple[float, float, float]:
    return _GROUP_COLORS.get(group, DEFAULT_BONE_COLOR)


def outline_width(size: float) -> float:
    return min(max(size * BONE_OUTLINE_WIDTH_RATIO, BONE_OUTLINE_MIN_WIDTH), BONE_OUTLINE_MAX_WIDTH)


LABEL_FONT_FAMILY = "Segoe UI"
LABEL_FONT_SIZE_PX = 16
LABEL_LATIN_FONT_SIZE_PX = 12
LABEL_TEXT_COLOR = (0.97, 0.97, 0.97)
LABEL_LATIN_COLOR = (0.65, 0.82, 0.90)
LABEL_BOX_COLOR = (0.04, 0.05, 0.07)
LABEL_BOX_ALPHA = 0.82
LABEL_BOX_BORDER_COLOR = (0.45, 0.55, 0.60)
LABEL_BOX_BORDER_ALPHA = 0.55
LEADER_LINE_COLOR = (0.80, 0.85, 0.85)

CONFIDENCE_OK_COLOR = (0.4, 0.9, 0.4)
CONFIDENCE_LOW_COLOR = (0.95, 0.7, 0.2)

# Persistent scope disclaimer shown in the corner of the video feed at all
# times (design doc section 1: "No clinical claims may be made") -- a
# credible teaching tool states its own limits rather than leaving the
# viewer to assume more precision than it offers.
SCOPE_DISCLAIMER = "Educational visualization only — not for medical diagnosis"
