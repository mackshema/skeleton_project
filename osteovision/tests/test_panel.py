"""Unit tests for ui.panel.apply_region_focus (design doc section 8/9)."""
from __future__ import annotations

from core.skeleton import SkeletonBuilder
from render import theme
from tests.conftest import make_landmarks
from ui.panel import apply_region_focus

FRAME_W, FRAME_H = 1280, 720


def _build_bones(landmarks):
    builder = SkeletonBuilder(FRAME_W, FRAME_H)
    smoothed = [(lm.x, lm.y, lm.z) for lm in landmarks]
    return builder.build(landmarks, smoothed)


def test_no_focus_leaves_everything_full_opacity(frontal_landmarks):
    bones = _build_bones(frontal_landmarks)
    apply_region_focus(bones, None)
    assert all(b.opacity_multiplier == 1.0 for b in bones)


def test_focus_dims_everything_outside_the_region(frontal_landmarks):
    bones = _build_bones(frontal_landmarks)
    apply_region_focus(bones, "Upper limb")

    in_region = [b for b in bones if b.group == "Upper limb"]
    out_of_region = [b for b in bones if b.group != "Upper limb"]
    assert in_region and out_of_region  # sanity: both sets non-empty for this pose

    assert all(b.opacity_multiplier == 1.0 for b in in_region)
    assert all(b.opacity_multiplier == theme.DIMMED_ALPHA for b in out_of_region)


def test_all_six_focus_regions_are_actually_produced_by_the_builder(frontal_landmarks):
    bones = _build_bones(frontal_landmarks)
    produced_groups = {b.group for b in bones}
    assert set(theme.FOCUS_REGIONS) <= produced_groups
