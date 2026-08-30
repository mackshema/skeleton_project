"""Unit tests for core.occlusion (design doc section 11/milestone 6)."""
from __future__ import annotations

from core.occlusion import TURN_Z_THRESHOLD, mean_visibility, sort_by_depth, suppress_when_turned
from core.skeleton import SkeletonBuilder
from tests.conftest import make_landmarks

FRAME_W, FRAME_H = 1280, 720


def _build_bones(landmarks):
    builder = SkeletonBuilder(FRAME_W, FRAME_H)
    smoothed = [(lm.x, lm.y, lm.z) for lm in landmarks]
    return builder.build(landmarks, smoothed)


def test_sternum_and_near_scapula_suppressed_for_a_turned_subject():
    # Shoulder z's differ well past the turn threshold: left shoulder much
    # farther from the camera than right -> subject has turned so their
    # right side faces the camera.
    landmarks = make_landmarks(overrides={
        11: {"z": 0.10 + TURN_Z_THRESHOLD + 0.1},  # shoulder_L, far
        12: {"z": 0.10},  # shoulder_R, near
    })
    bones = _build_bones(landmarks)
    bones = suppress_when_turned(bones, landmarks)

    sternum = next(b for b in bones if b.id == "sternum")
    scapula_r = next(b for b in bones if b.id == "scapula_r")
    scapula_l = next(b for b in bones if b.id == "scapula_l")

    assert sternum.visible is False
    assert scapula_r.visible is False  # near side, suppressed
    assert scapula_l.visible is True  # far side, still shown


def test_nothing_suppressed_for_a_roughly_frontal_subject(frontal_landmarks):
    bones = _build_bones(frontal_landmarks)
    bones = suppress_when_turned(bones, frontal_landmarks)

    sternum = next(b for b in bones if b.id == "sternum")
    scapula_r = next(b for b in bones if b.id == "scapula_r")
    scapula_l = next(b for b in bones if b.id == "scapula_l")

    assert sternum.visible is True
    assert scapula_r.visible is True
    assert scapula_l.visible is True


def test_sort_by_depth_puts_nearest_last():
    landmarks = make_landmarks()
    bones = _build_bones(landmarks)
    sorted_bones = sort_by_depth(bones)

    depths = [b.depth for b in sorted_bones]
    assert depths == sorted(depths, reverse=True)


def test_mean_visibility_averages_the_given_indices():
    landmarks = make_landmarks(overrides={11: {"visibility": 1.0}, 12: {"visibility": 0.0}})
    assert mean_visibility(landmarks, (11, 12)) == 0.5
