"""Unit tests for the presence gate in core.pose.

Regression coverage for a real bug: the presence gate originally averaged
shoulder AND hip visibility, so it never passed for typical chest-up
webcam framing (hips routinely out of frame), and the entire overlay --
bones and labels alike -- silently rendered nothing. These tests exercise
the same threshold logic PoseEstimator._on_result uses, without needing a
live camera or the actual model file.
"""
from __future__ import annotations

from core.pose import CORE_LANDMARK_INDICES, PRESENCE_VISIBILITY_THRESHOLD
from tests.conftest import make_landmarks


def _is_present(landmarks) -> bool:
    visibilities = [landmarks[i].visibility for i in CORE_LANDMARK_INDICES]
    return (sum(visibilities) / len(visibilities)) > PRESENCE_VISIBILITY_THRESHOLD


def test_presence_gate_passes_for_typical_chest_up_webcam_framing():
    landmarks = make_landmarks(overrides={
        11: {"visibility": 0.95}, 12: {"visibility": 0.95},  # shoulders: in frame
        23: {"visibility": 0.05}, 24: {"visibility": 0.05},  # hips: out of frame
    })
    assert _is_present(landmarks)


def test_presence_gate_passes_for_full_body_framing(frontal_landmarks):
    assert _is_present(frontal_landmarks)


def test_presence_gate_fails_when_nobody_is_actually_there():
    landmarks = make_landmarks(visibility=0.05)
    assert not _is_present(landmarks)
