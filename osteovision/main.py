"""OsteoVision entry point.

Educational augmented-reality anatomy tool: performs markerless pose
estimation on a webcam or video feed and renders an anatomically-modelled
skeleton overlay registered to the detected joints. This is not a medical
imaging or diagnostic device -- see README.md for the full scope statement.
"""
from __future__ import annotations

import argparse
import sys

from PySide6.QtWidgets import QApplication

from ui.window import APP_STYLESHEET, MainWindow


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="OsteoVision - real-time anatomical skeleton overlay"
    )
    parser.add_argument(
        "--source",
        default="0",
        help="Camera index (e.g. 0) or path to a video file. Default: 0",
    )
    return parser.parse_args(argv)


def resolve_source(raw: str) -> int | str:
    try:
        return int(raw)
    except ValueError:
        return raw


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    source = resolve_source(args.source)

    app = QApplication(sys.argv)
    app.setStyleSheet(APP_STYLESHEET)
    window = MainWindow(source=source)
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
