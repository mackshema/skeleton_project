"""MediaPipe Pose Landmarker wrapper (LIVE_STREAM mode).

Inference runs asynchronously: detect_async() returns immediately and the
result arrives later on a callback from a MediaPipe-managed thread. Results
are stored with the same latest-wins policy as core.capture.FrameGrabber,
so a UI or downstream stage polling this class always sees the newest
available pose rather than a growing backlog.
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

from core.capture import FrameGrabber
from core.paths import resource_path

DEFAULT_MODEL_PATH = resource_path("models", "pose_landmarker_full.task")

# BlazePose's fixed 33-landmark index layout (see design doc section 4).
# Named indices for readability elsewhere in the codebase.
NOSE = 0
SHOULDER_L, SHOULDER_R = 11, 12
ELBOW_L, ELBOW_R = 13, 14
WRIST_L, WRIST_R = 15, 16
PINKY_L, PINKY_R = 17, 18
INDEX_L, INDEX_R = 19, 20
THUMB_L, THUMB_R = 21, 22
HIP_L, HIP_R = 23, 24
KNEE_L, KNEE_R = 25, 26
ANKLE_L, ANKLE_R = 27, 28
HEEL_L, HEEL_R = 29, 30
FOOT_INDEX_L, FOOT_INDEX_R = 31, 32
EAR_L, EAR_R = 7, 8
MOUTH_L, MOUTH_R = 9, 10

# Skeletal topology for the raw debug overlay (milestone 2) -- the standard
# BlazePose 33-point connection set: face, arms, torso, legs.
POSE_CONNECTIONS: tuple[tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 7), (0, 4), (4, 5), (5, 6), (6, 8),
    (9, 10),
    (11, 12), (11, 13), (13, 15), (15, 17), (15, 19), (15, 21), (17, 19),
    (12, 14), (14, 16), (16, 18), (16, 20), (16, 22), (18, 20),
    (11, 23), (12, 24), (23, 24),
    (23, 25), (25, 27), (27, 29), (29, 31), (27, 31),
    (24, 26), (26, 28), (28, 30), (30, 32), (28, 32),
)

# Used as the "is anyone actually there" gate (design doc section 6, rule
# 4/5). Deliberately shoulders-only, not shoulders+hips: most webcams are
# framed chest-up (mounted on a monitor at head/chest height), so hips are
# routinely out of frame during completely normal use. Requiring hip
# visibility here made the presence gate fail -- and the whole overlay
# render nothing -- for the overwhelmingly common case of someone just
# sitting in front of their laptop. Individual leg/pelvis bones still gate
# on their own landmark visibility in core.skeleton, so they correctly
# don't render when hips aren't visible; this constant only controls
# whether *anything* renders at all.
CORE_LANDMARK_INDICES = (SHOULDER_L, SHOULDER_R)
PRESENCE_VISIBILITY_THRESHOLD = 0.6


class ModelNotFoundError(RuntimeError):
    pass


@dataclass
class PoseResult:
    landmarks: list | None  # normalized image-space landmarks (x, y, z, visibility, presence)
    world_landmarks: list | None  # metric 3D landmarks, hip-centered
    segmentation_mask: np.ndarray | None
    timestamp_ms: int
    is_present: bool


class PoseEstimator:
    def __init__(self, model_path: Path | str = DEFAULT_MODEL_PATH) -> None:
        self._model_path = Path(model_path)
        if not self._model_path.exists():
            raise ModelNotFoundError(
                f"Pose model not found at {self._model_path}. "
                "Download pose_landmarker_full.task from Google AI Edge into models/."
            )
        self._lock = threading.Lock()
        self._latest_result: PoseResult | None = None
        self._landmarker: mp_vision.PoseLandmarker | None = None

    def start(self) -> None:
        options = mp_vision.PoseLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(self._model_path)),
            running_mode=mp_vision.RunningMode.LIVE_STREAM,
            output_segmentation_masks=True,
            result_callback=self._on_result,
        )
        self._landmarker = mp_vision.PoseLandmarker.create_from_options(options)

    def stop(self) -> None:
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None

    def detect_async(self, frame_rgb: np.ndarray, timestamp_ms: int) -> None:
        if self._landmarker is None:
            return
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
        self._landmarker.detect_async(mp_image, timestamp_ms)

    def _on_result(self, result, output_image, timestamp_ms: int) -> None:
        landmarks = None
        world_landmarks = None
        mask = None
        is_present = False

        if result.pose_landmarks:
            landmarks = result.pose_landmarks[0]
            world_landmarks = result.pose_world_landmarks[0] if result.pose_world_landmarks else None
            visibilities = [landmarks[i].visibility for i in CORE_LANDMARK_INDICES]
            is_present = (sum(visibilities) / len(visibilities)) > PRESENCE_VISIBILITY_THRESHOLD

        if result.segmentation_masks:
            mask = result.segmentation_masks[0].numpy_view()

        pose_result = PoseResult(
            landmarks=landmarks,
            world_landmarks=world_landmarks,
            segmentation_mask=mask,
            timestamp_ms=timestamp_ms,
            is_present=is_present,
        )
        with self._lock:
            self._latest_result = pose_result

    def latest(self) -> PoseResult | None:
        with self._lock:
            return self._latest_result


class PoseWorker:
    """Feeds frames from a FrameGrabber into a PoseEstimator on a background
    thread, so inference never runs on the UI thread. If inference falls
    behind the camera's frame rate, intervening frames are simply skipped --
    the same drop-don't-queue policy as the rest of the pipeline.
    """

    def __init__(
        self,
        grabber: FrameGrabber,
        estimator: PoseEstimator,
        poll_interval_s: float = 0.01,
    ) -> None:
        self._grabber = grabber
        self._estimator = estimator
        self._poll_interval_s = poll_interval_s
        self._thread: threading.Thread | None = None
        self._running = False
        self._last_timestamp_ms = -1

    def start(self) -> None:
        self._estimator.start()
        self._running = True
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        self._estimator.stop()

    def _run(self) -> None:
        while self._running:
            frame_bgr, timestamp_ms = self._grabber.latest()
            if frame_bgr is not None:
                ts = int(timestamp_ms)
                if ts > self._last_timestamp_ms:
                    self._last_timestamp_ms = ts
                    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                    self._estimator.detect_async(frame_rgb, ts)
            time.sleep(self._poll_interval_s)

    def latest_result(self) -> PoseResult | None:
        return self._estimator.latest()
