"""Shared rendering logic for the golden-frame test and its generator
script, so both build the exact same frame from the exact same landmarks.
"""
from __future__ import annotations

import numpy as np

from core.skeleton import SkeletonBuilder
from render.painter import BoneLayer, composite_bgra_over_bgr
from tests.conftest import FRONTAL_STANDING_COORDS, make_landmarks

GOLDEN_FRAME_WIDTH = 1280
GOLDEN_FRAME_HEIGHT = 720
BACKGROUND_GRAY = 40


def render_golden_frame() -> np.ndarray:
    landmarks = make_landmarks(FRONTAL_STANDING_COORDS)
    smoothed = [(lm.x, lm.y, lm.z) for lm in landmarks]

    builder = SkeletonBuilder(GOLDEN_FRAME_WIDTH, GOLDEN_FRAME_HEIGHT)
    bones = builder.build(landmarks, smoothed)

    layer = BoneLayer(GOLDEN_FRAME_WIDTH, GOLDEN_FRAME_HEIGHT)
    bgra = layer.render(bones)

    frame = np.full((GOLDEN_FRAME_HEIGHT, GOLDEN_FRAME_WIDTH, 3), BACKGROUND_GRAY, dtype=np.uint8)
    composite_bgra_over_bgr(frame, bgra)
    return frame
