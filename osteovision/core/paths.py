"""Resource path resolution that works both from source and from a
PyInstaller-frozen .exe (design doc section 2/10).

PyInstaller extracts bundled data files to a temporary directory exposed
as sys._MEIPASS at runtime; when running from source there is no such
directory and paths are relative to the osteovision/ package root instead.
"""
from __future__ import annotations

import sys
from pathlib import Path


def resource_path(*parts: str) -> Path:
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        base = Path(sys._MEIPASS)
    else:
        base = Path(__file__).resolve().parent.parent  # osteovision/ package root
    return base.joinpath(*parts)
