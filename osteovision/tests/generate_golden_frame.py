"""Regenerate the committed golden-frame reference image.

Run manually after an intentional rendering change:
    python tests/generate_golden_frame.py
Then review the diff to tests/golden/skeleton_frontal.png before committing.
"""
from __future__ import annotations

from pathlib import Path

import cv2

from tests.render_helpers import render_golden_frame

GOLDEN_PATH = Path(__file__).parent / "golden" / "skeleton_frontal.png"


def main() -> None:
    GOLDEN_PATH.parent.mkdir(parents=True, exist_ok=True)
    frame = render_golden_frame()
    cv2.imwrite(str(GOLDEN_PATH), frame)
    print(f"Wrote {GOLDEN_PATH}")


if __name__ == "__main__":
    main()
