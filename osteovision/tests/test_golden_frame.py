"""Golden-frame regression test (design doc section 11).

Renders one fixed landmark array and compares it against a committed
reference PNG with a small per-pixel tolerance, catching accidental
rendering regressions (e.g. a bone silhouette changing shape) that unit
tests on geometry alone wouldn't notice.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from tests.render_helpers import render_golden_frame

GOLDEN_PATH = Path(__file__).parent / "golden" / "skeleton_frontal.png"
MEAN_ABS_DIFF_TOLERANCE = 2.0  # out of 255, averaged over all pixels/channels


@pytest.mark.skipif(not GOLDEN_PATH.exists(), reason="golden reference not generated yet")
def test_rendered_frame_matches_golden_reference():
    actual = render_golden_frame()
    expected = cv2.imread(str(GOLDEN_PATH))

    assert actual.shape == expected.shape
    mean_abs_diff = np.abs(actual.astype(np.int16) - expected.astype(np.int16)).mean()
    assert mean_abs_diff <= MEAN_ABS_DIFF_TOLERANCE, (
        f"Rendered frame differs from golden reference by {mean_abs_diff:.2f} "
        f"(tolerance {MEAN_ABS_DIFF_TOLERANCE}). If this change is intentional, "
        "regenerate with `python tests/generate_golden_frame.py`."
    )
