"""Shared test fixtures: synthetic pose landmark sets.

Live webcam testing is slow and irreproducible (design doc section 11), so
unit tests exercise the skeleton/render pipeline against fixed, hand-built
landmark arrays instead of a real camera.
"""
from __future__ import annotations

from dataclasses import dataclass

import pytest


@dataclass
class FakeLandmark:
    x: float
    y: float
    z: float
    visibility: float
    presence: float = 1.0


# A frontal standing pose, normalized [0, 1] image-space coordinates,
# covering all 33 BlazePose landmark indices (design doc section 4).
FRONTAL_STANDING_COORDS: dict[int, tuple[float, float, float]] = {
    0: (0.50, 0.10, 0.0), 1: (0.485, 0.095, 0.0), 2: (0.478, 0.095, 0.0), 3: (0.471, 0.096, 0.0),
    4: (0.515, 0.095, 0.0), 5: (0.522, 0.095, 0.0), 6: (0.529, 0.096, 0.0), 7: (0.465, 0.10, 0.0),
    8: (0.535, 0.10, 0.0), 9: (0.485, 0.125, 0.0), 10: (0.515, 0.125, 0.0),
    11: (0.40, 0.25, 0.0), 12: (0.60, 0.25, 0.0),
    13: (0.32, 0.40, 0.05), 14: (0.68, 0.40, 0.05),
    15: (0.28, 0.55, 0.1), 16: (0.72, 0.55, 0.1),
    17: (0.26, 0.58, 0.12), 18: (0.74, 0.58, 0.12),
    19: (0.27, 0.585, 0.11), 20: (0.73, 0.585, 0.11),
    21: (0.30, 0.565, 0.08), 22: (0.70, 0.565, 0.08),
    23: (0.44, 0.55, 0.0), 24: (0.56, 0.55, 0.0),
    25: (0.43, 0.75, 0.02), 26: (0.57, 0.75, 0.02),
    27: (0.42, 0.95, 0.04), 28: (0.58, 0.95, 0.04),
    29: (0.41, 0.97, 0.05), 30: (0.59, 0.97, 0.05),
    31: (0.40, 0.98, 0.03), 32: (0.60, 0.98, 0.03),
}


def make_landmarks(
    coords: dict[int, tuple[float, float, float]] = FRONTAL_STANDING_COORDS,
    visibility: float = 0.95,
    overrides: dict[int, dict] | None = None,
) -> list[FakeLandmark]:
    """Build a 33-element landmark list from a coordinate map. `overrides`
    lets a test replace specific fields (e.g. visibility=0.0) on specific
    landmark indices without redefining the whole pose."""
    overrides = overrides or {}
    landmarks = []
    for i in range(33):
        x, y, z = coords[i]
        fields = {"x": x, "y": y, "z": z, "visibility": visibility}
        fields.update(overrides.get(i, {}))
        landmarks.append(FakeLandmark(**fields))
    return landmarks


@pytest.fixture
def frontal_landmarks() -> list[FakeLandmark]:
    return make_landmarks()
