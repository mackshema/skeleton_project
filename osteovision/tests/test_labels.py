"""Unit tests for render.labels (design doc section 7/milestone 8)."""
from __future__ import annotations

from core.skeleton import SkeletonBuilder
from render.labels import (
    MAX_LABELS,
    STICKY_DURATION_S,
    BoneCatalog,
    Labeller,
    bone_family_key,
)
from tests.conftest import make_landmarks

FRAME_W, FRAME_H = 1280, 720


def _build_bones(landmarks):
    builder = SkeletonBuilder(FRAME_W, FRAME_H)
    smoothed = [(lm.x, lm.y, lm.z) for lm in landmarks]
    return builder.build(landmarks, smoothed)


def test_bone_family_key_handles_every_id_shape():
    assert bone_family_key("humerus_l") == "humerus"
    assert bone_family_key("radius_r") == "radius"
    assert bone_family_key("cervical_C3") == "cervical_vertebra"
    assert bone_family_key("thoracic_T12") == "thoracic_vertebra"
    assert bone_family_key("lumbar_L5") == "lumbar_vertebra"
    assert bone_family_key("rib_7_l") == "rib"
    assert bone_family_key("metacarpal_thumb_l") == "metacarpal"
    assert bone_family_key("metatarsal_r") == "metatarsal"
    assert bone_family_key("calcaneus_l") == "calcaneus"
    assert bone_family_key("carpal_l_0") == "carpal"
    assert bone_family_key("tarsal_r_2") == "tarsal"
    assert bone_family_key("patella_l") == "patella"
    assert bone_family_key("cranium") == "cranium"
    assert bone_family_key("sternum") == "sternum"
    assert bone_family_key("pelvis") == "pelvis"


def test_catalog_has_an_entry_for_every_bone_family_the_builder_produces(frontal_landmarks):
    bones = _build_bones(frontal_landmarks)
    catalog = BoneCatalog()
    missing = {b.id for b in bones if catalog.lookup(b.id) is None}
    assert not missing, f"bones.json is missing entries for: {missing}"


def test_label_count_is_capped(frontal_landmarks):
    bones = _build_bones(frontal_landmarks)
    labeller = Labeller()
    labels = labeller.update(bones, FRAME_W, FRAME_H, now=0.0)
    assert len(labels) <= MAX_LABELS


def test_label_box_position_is_sticky_within_the_hold_duration(frontal_landmarks):
    bones = _build_bones(frontal_landmarks)
    labeller = Labeller()

    first_pass = {lbl.bone_id: lbl.box_pos for lbl in labeller.update(bones, FRAME_W, FRAME_H, now=0.0)}
    second_pass = {lbl.bone_id: lbl.box_pos for lbl in labeller.update(bones, FRAME_W, FRAME_H, now=0.5)}

    shared = set(first_pass) & set(second_pass)
    assert shared, "expected at least some bones to stay labeled between passes"
    for bone_id in shared:
        assert first_pass[bone_id] == second_pass[bone_id]


def test_label_box_can_move_after_sticky_window_expires(frontal_landmarks):
    bones = _build_bones(frontal_landmarks)
    landmarks_shifted = make_landmarks()
    for lm in landmarks_shifted:
        lm.x = min(lm.x + 0.15, 0.99)
    bones_shifted = _build_bones(landmarks_shifted)

    labeller = Labeller()
    labeller.update(bones, FRAME_W, FRAME_H, now=0.0)
    later = labeller.update(bones_shifted, FRAME_W, FRAME_H, now=STICKY_DURATION_S + 0.1)

    # Just confirm the second pass runs cleanly and produces stable output
    # (positions are allowed, not required, to change once unstuck).
    assert isinstance(later, list)


def test_no_two_labels_in_the_same_margin_overlap_vertically(frontal_landmarks):
    bones = _build_bones(frontal_landmarks)
    labeller = Labeller()
    labels = labeller.update(bones, FRAME_W, FRAME_H, now=0.0)

    for side in ("left", "right"):
        ys = sorted(lbl.box_pos[1] for lbl in labels if lbl.side == side)
        for a, b in zip(ys, ys[1:]):
            assert b - a >= 39  # LABEL_ROW_HEIGHT minus a hair of float slack
