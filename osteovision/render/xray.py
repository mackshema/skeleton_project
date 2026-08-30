"""X-ray mode compositing (design doc section 8, view mode 3).

Inside the person segmentation mask, the frame becomes an inverted,
contrast-boosted greyscale "X-ray plate" with bones drawn as a glowing
overlay; outside the mask the original video frame is left untouched, so
only the subject's own silhouette gets the effect.
"""
from __future__ import annotations

import cv2
import numpy as np


def apply_xray_background(frame_bgr: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Returns a new frame: inside `mask` (float, 0..1, HxW or HxWx1), the
    frame becomes an inverted contrast-boosted greyscale plate; outside the
    mask the original frame is untouched."""
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    inverted = 255 - gray
    boosted = cv2.convertScaleAbs(inverted, alpha=1.6, beta=-40)
    xray_bgr = cv2.cvtColor(boosted, cv2.COLOR_GRAY2BGR)

    mask_2d = mask[:, :, 0] if mask.ndim == 3 else mask
    if mask_2d.shape != frame_bgr.shape[:2]:
        mask_2d = cv2.resize(mask_2d, (frame_bgr.shape[1], frame_bgr.shape[0]))
    mask_3c = mask_2d.astype(np.float32)[:, :, None]

    out = frame_bgr.astype(np.float32) * (1 - mask_3c) + xray_bgr.astype(np.float32) * mask_3c
    return np.clip(out, 0, 255).astype(np.uint8)


def add_bone_glow(frame_bgr: np.ndarray, bone_layer_bgra: np.ndarray, strength: float = 0.7) -> None:
    """Adds an additive soft glow from the rendered bone layer on top of
    frame_bgr, in place, so bones read as luminous against the dark X-ray
    backdrop rather than flat-shaded."""
    alpha = bone_layer_bgra[:, :, 3].astype(np.float32) * (1.0 / 255.0)
    blurred_alpha = cv2.GaussianBlur(alpha, (0, 0), sigmaX=6)
    glow_color = bone_layer_bgra[:, :, :3].astype(np.float32)
    glow = blurred_alpha[:, :, None] * glow_color * strength
    out = frame_bgr.astype(np.float32) + glow
    frame_bgr[:] = np.clip(out, 0, 255).astype(np.uint8)
