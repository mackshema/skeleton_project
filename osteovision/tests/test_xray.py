"""Unit tests for render.xray (design doc section 8, view mode 3)."""
from __future__ import annotations

import numpy as np

from render.xray import add_bone_glow, apply_xray_background


def test_pixels_outside_mask_are_unchanged():
    frame = np.full((40, 40, 3), 120, dtype=np.uint8)
    mask = np.zeros((40, 40), dtype=np.float32)
    mask[:, :20] = 1.0  # left half is "the subject"

    out = apply_xray_background(frame, mask)

    assert np.array_equal(out[:, 20:], frame[:, 20:])  # untouched outside the mask
    assert not np.array_equal(out[:, :20], frame[:, :20])  # transformed inside it


def test_xray_output_has_same_shape_and_dtype():
    frame = np.random.randint(0, 255, (30, 50, 3), dtype=np.uint8)
    mask = np.ones((30, 50), dtype=np.float32)
    out = apply_xray_background(frame, mask)
    assert out.shape == frame.shape
    assert out.dtype == np.uint8


def test_glow_only_brightens_where_bone_layer_has_alpha():
    frame = np.full((40, 40, 3), 10, dtype=np.uint8)
    layer = np.zeros((40, 40, 4), dtype=np.uint8)
    layer[10:30, 10:30, :3] = 200
    layer[10:30, 10:30, 3] = 255

    before = frame.copy()
    add_bone_glow(frame, layer)

    assert frame[20, 20].mean() > before[20, 20].mean()  # brighter under the bone
    assert frame[0, 0].mean() >= before[0, 0].mean()  # far corner: unchanged or negligibly blurred
