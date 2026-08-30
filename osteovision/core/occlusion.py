"""Occlusion and honesty rules (design doc section 6).

The overlay must never assert more than the pose model actually supports:
bones anchored to low-visibility landmarks are already omitted at
construction time (core.skeleton), but two further rules need the full
bone list plus the original landmarks to apply:

1. When the subject is turned away from the camera, frontal-only
   structures (the sternum) and the near-side scapula stop being anatomically
   sensible to render and are suppressed.
2. Bones must be painted back-to-front by depth so a raised arm correctly
   occludes the ribcage behind it, rather than in construction order.
"""
from __future__ import annotations

from core.pose import SHOULDER_L, SHOULDER_R
from core.skeleton import Bone

# How far apart the shoulders' z-values (normalized landmark depth, not
# pixels) need to be before the subject is considered turned rather than
# just naturally facing slightly off-camera.
TURN_Z_THRESHOLD = 0.08


def turn_signed_amount(landmarks) -> float:
    """Positive when the subject's left shoulder is farther from the
    camera than their right (turned so their right side faces the camera),
    negative the other way. Magnitude below TURN_Z_THRESHOLD means
    "roughly frontal". Takes the raw (unsmoothed-or-smoothed, either is
    fine) landmark list -- only .z on the two shoulder indices is used."""
    return landmarks[SHOULDER_L].z - landmarks[SHOULDER_R].z


def suppress_when_turned(bones: list[Bone], landmarks) -> list[Bone]:
    """Marks the sternum and the near-side scapula as not visible when the
    torso is turned enough that a frontal projection no longer makes
    anatomical sense (design doc section 6, rule 2)."""
    turn = turn_signed_amount(landmarks)
    if abs(turn) <= TURN_Z_THRESHOLD:
        return bones

    # turn > 0: left shoulder is farther away -> the camera sees more of
    # the right side -> the right side is "near".
    near_side = "R" if turn > 0 else "L"

    for bone in bones:
        if bone.id == "sternum":
            bone.visible = False
        elif bone.id == f"scapula_{near_side.lower()}":
            bone.visible = False

    return bones


def sort_by_depth(bones: list[Bone]) -> list[Bone]:
    """Back-to-front draw order. MediaPipe's z convention is smaller-is-
    closer-to-camera, so farthest (largest z) is painted first and nearest
    last, on top -- a raised arm then correctly paints over the ribcage
    behind it."""
    return sorted(bones, key=lambda b: b.depth, reverse=True)


def mean_visibility(landmarks, indices) -> float:
    """Average visibility over a set of landmark indices, used both for the
    presence gate (core.pose) and the UI confidence badge."""
    values = [landmarks[i].visibility for i in indices]
    return sum(values) / len(values) if values else 0.0
