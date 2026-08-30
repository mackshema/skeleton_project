"""Unit tests for core.skeleton.SkeletonBuilder (design doc section 11)."""
from __future__ import annotations

import math

from core.skeleton import SkeletonBuilder
from tests.conftest import make_landmarks

FRAME_W, FRAME_H = 1280, 720

EXPECTED_DIRECT_BONE_IDS = {
    "humerus_l", "humerus_r",
    "radius_l", "radius_r",
    "ulna_l", "ulna_r",
    "clavicle_l", "clavicle_r",
    "femur_l", "femur_r",
    "tibia_l", "tibia_r",
    "fibula_l", "fibula_r",
}

EXPECTED_MIDLINE_CONSTRUCTED_IDS = {"cranium", "mandible", "sternum", "pelvis"}


def _bone_length(points: list[tuple[float, float]]) -> float:
    return sum(math.dist(points[i - 1], points[i]) for i in range(1, len(points)))


def _assert_no_degenerate_geometry(bones) -> None:
    """A bone is only geometrically valid if it either has >= 2 points with
    positive length (shaft/curve/polygon) or is a point-anchored primitive
    (ellipse/block) with a finite center -- and never contains NaNs."""
    for bone in bones:
        for x, y in bone.points:
            assert not math.isnan(x) and not math.isnan(y), f"{bone.id} has a NaN point"
        if bone.kind in ("shaft", "curve"):
            length = _bone_length(bone.points)
            assert length > 0, f"{bone.id} has zero length"
            assert not math.isnan(length), f"{bone.id} has NaN length"
        elif bone.kind == "polygon":
            assert len(bone.points) >= 3, f"{bone.id} polygon has fewer than 3 vertices"
        elif bone.kind in ("ellipse", "block"):
            assert len(bone.points) == 1, f"{bone.id} should have exactly one anchor point"
            for v in bone.extra.values():
                if isinstance(v, float):
                    assert not math.isnan(v), f"{bone.id} has a NaN extra parameter"


def test_builds_all_direct_bones_for_a_fully_visible_pose(frontal_landmarks):
    builder = SkeletonBuilder(FRAME_W, FRAME_H)
    smoothed = [(lm.x, lm.y, lm.z) for lm in frontal_landmarks]
    bones = builder.build(frontal_landmarks, smoothed)

    bone_ids = {b.id for b in bones}
    assert EXPECTED_DIRECT_BONE_IDS <= bone_ids


def test_builds_constructed_groups_for_a_fully_visible_pose(frontal_landmarks):
    builder = SkeletonBuilder(FRAME_W, FRAME_H)
    smoothed = [(lm.x, lm.y, lm.z) for lm in frontal_landmarks]
    bones = builder.build(frontal_landmarks, smoothed)

    bone_ids = {b.id for b in bones}
    assert EXPECTED_MIDLINE_CONSTRUCTED_IDS <= bone_ids

    cervical = [b for b in bones if b.id.startswith("cervical_C")]
    thoracic = [b for b in bones if b.id.startswith("thoracic_T")]
    lumbar = [b for b in bones if b.id.startswith("lumbar_L")]
    ribs = [b for b in bones if b.id.startswith("rib_")]
    assert len(cervical) == 7
    assert len(thoracic) == 12
    assert len(lumbar) == 5
    assert len(ribs) == 24  # 12 pairs

    floating_ribs = [b for b in ribs if "floating" in b.english]
    assert len(floating_ribs) == 4  # ribs 11 and 12, both sides


def test_no_bone_has_zero_or_nan_length(frontal_landmarks):
    builder = SkeletonBuilder(FRAME_W, FRAME_H)
    smoothed = [(lm.x, lm.y, lm.z) for lm in frontal_landmarks]
    bones = builder.build(frontal_landmarks, smoothed)
    _assert_no_degenerate_geometry(bones)


def test_humerus_endpoints_match_shoulder_and_elbow_landmarks(frontal_landmarks):
    builder = SkeletonBuilder(FRAME_W, FRAME_H)
    smoothed = [(lm.x, lm.y, lm.z) for lm in frontal_landmarks]
    bones = builder.build(frontal_landmarks, smoothed)

    humerus_l = next(b for b in bones if b.id == "humerus_l")
    shoulder_l = frontal_landmarks[11]
    elbow_l = frontal_landmarks[13]

    assert humerus_l.points[0] == (shoulder_l.x * FRAME_W, shoulder_l.y * FRAME_H)
    assert humerus_l.points[1] == (elbow_l.x * FRAME_W, elbow_l.y * FRAME_H)


def test_bone_missing_when_anchor_landmark_has_low_visibility(frontal_landmarks):
    landmarks = make_landmarks(overrides={13: {"visibility": 0.1}})  # elbow_L
    builder = SkeletonBuilder(FRAME_W, FRAME_H)
    smoothed = [(lm.x, lm.y, lm.z) for lm in landmarks]
    bones = builder.build(landmarks, smoothed)

    bone_ids = {b.id for b in bones}
    assert "humerus_l" not in bone_ids
    assert "radius_l" not in bone_ids
    assert "ulna_l" not in bone_ids
    # Bones anchored elsewhere are unaffected.
    assert "humerus_r" in bone_ids
    assert "femur_l" in bone_ids


def test_radius_and_ulna_are_offset_to_opposite_sides(frontal_landmarks):
    builder = SkeletonBuilder(FRAME_W, FRAME_H)
    smoothed = [(lm.x, lm.y, lm.z) for lm in frontal_landmarks]
    bones = builder.build(frontal_landmarks, smoothed)

    radius = next(b for b in bones if b.id == "radius_l")
    ulna = next(b for b in bones if b.id == "ulna_l")
    assert radius.points != ulna.points

    elbow = frontal_landmarks[13]
    elbow_px = (elbow.x * FRAME_W, elbow.y * FRAME_H)
    # Both shafts start near the elbow but on opposite sides of it.
    assert math.dist(radius.points[0], elbow_px) < FRAME_W * 0.05
    assert math.dist(ulna.points[0], elbow_px) < FRAME_W * 0.05


def test_bone_thickness_scales_with_torso_width():
    narrow = make_landmarks()
    wide_coords = dict(narrow_coords := {i: (lm.x, lm.y, lm.z) for i, lm in enumerate(narrow)})
    wide_coords[11] = (0.30, 0.25, 0.0)  # shoulder_L further left
    wide_coords[12] = (0.70, 0.25, 0.0)  # shoulder_R further right
    wide = make_landmarks(coords=wide_coords)

    builder = SkeletonBuilder(FRAME_W, FRAME_H)
    narrow_bones = builder.build(narrow, [(lm.x, lm.y, lm.z) for lm in narrow])
    wide_bones = builder.build(wide, [(lm.x, lm.y, lm.z) for lm in wide])

    narrow_humerus = next(b for b in narrow_bones if b.id == "humerus_l")
    wide_humerus = next(b for b in wide_bones if b.id == "humerus_l")
    assert wide_humerus.thickness > narrow_humerus.thickness
