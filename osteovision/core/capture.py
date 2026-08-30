"""Threaded webcam/video reader with latest-frame-wins semantics.

The UI thread must never block on I/O, and later pipeline stages (pose
inference) are slower than the camera's native frame rate. Rather than
queuing frames for a slow consumer -- which would grow end-to-end latency
without bound -- this grabber keeps only the single most recent frame.
Consumers that poll slower than the source simply skip older frames.
"""
from __future__ import annotations

import threading
import time

import cv2
import numpy as np


class CaptureError(RuntimeError):
    """Raised when a video source cannot be opened or read."""


class FrameGrabber:
    def __init__(
        self,
        source: int | str = 0,
        target_width: int = 1280,
        target_height: int = 720,
    ) -> None:
        self._source = source
        self._target_width = target_width
        self._target_height = target_height
        self._is_file = isinstance(source, str)

        self._cap: cv2.VideoCapture | None = None
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._latest_frame: np.ndarray | None = None
        self._latest_timestamp_ms: float = 0.0
        self._running = False

    def open(self) -> None:
        cap = cv2.VideoCapture(self._source)
        if not cap.isOpened():
            if self._is_file:
                raise CaptureError(f"Could not open video file: {self._source!r}")
            raise CaptureError(
                f"Could not open camera {self._source!r}. "
                "It may not exist, or may be in use by another application."
            )
        if not self._is_file:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self._target_width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self._target_height)
        self._cap = cap

    def start(self) -> None:
        if self._cap is None:
            self.open()
        self._running = True
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def _run(self) -> None:
        assert self._cap is not None
        start_time = time.monotonic()

        # Video files have a fixed frame rate; pace reads to match it so
        # the file doesn't play back faster than real time. A live camera
        # already blocks on read() at its own capture rate, so no pacing
        # is needed there.
        frame_interval = None
        if self._is_file:
            fps = self._cap.get(cv2.CAP_PROP_FPS) or 30.0
            frame_interval = 1.0 / fps

        while self._running:
            ok, frame = self._cap.read()
            if not ok:
                if self._is_file:
                    self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                time.sleep(0.01)
                continue

            timestamp_ms = (time.monotonic() - start_time) * 1000.0
            with self._lock:
                self._latest_frame = frame
                self._latest_timestamp_ms = timestamp_ms

            if frame_interval is not None:
                time.sleep(frame_interval)

    def latest(self) -> tuple[np.ndarray | None, float]:
        """Return a copy of the most recent frame, or (None, 0.0) if none yet."""
        with self._lock:
            if self._latest_frame is None:
                return None, 0.0
            return self._latest_frame.copy(), self._latest_timestamp_ms

    @property
    def is_open(self) -> bool:
        return self._cap is not None and self._cap.isOpened()
