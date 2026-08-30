"""Main application window.

Milestone 1: live camera feed rendered into a QLabel with an FPS counter
in the status bar. The capture thread (core.capture.FrameGrabber) runs
independently; this window polls it on a QTimer rather than blocking,
so a stalled or slow camera never freezes the UI.

Milestone 2: raw pose landmarks tracked via a PoseWorker running inference
on its own background thread (kept available as an OpenCV debug overlay,
see SHOW_RAW_LANDMARKS).

Milestone 3: landmarks are smoothed with a One Euro filter before use.

Milestone 4: smoothed landmarks are converted to bone primitives
(core.skeleton.SkeletonBuilder) and rendered as anatomically-tapered
shafts via a Cairo BoneLayer, composited over the video frame.
"""
from __future__ import annotations

import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QStatusBar,
    QWidget,
)

from core.capture import CaptureError, FrameGrabber
from core.occlusion import mean_visibility, suppress_when_turned
from core.pose import CORE_LANDMARK_INDICES, POSE_CONNECTIONS, ModelNotFoundError, PoseEstimator, PoseWorker
from core.skeleton import SkeletonBuilder
from core.smoothing import LandmarkSmoother
from render import theme
from render.labels import Labeller
from render.painter import BoneLayer, composite_bgra_over_bgr
from render.xray import add_bone_glow, apply_xray_background
from ui.panel import RegionPanel, apply_region_focus

# Applied at the QApplication level (see main.py) so the whole app -- main
# window, side panel, dialogs -- reads as one cohesive piece of software
# rather than a collection of default-styled widgets.
APP_STYLESHEET = """
QMainWindow, QWidget { background-color: #14171c; }
QStatusBar { background-color: #1b1f26; color: #cfd6dc; border-top: 1px solid #2a2f37; }
QStatusBar QLabel { color: #cfd6dc; padding: 0 6px; }
QLabel { color: #dbe1e6; }
QPushButton {
    background-color: #1f242c;
    color: #dbe1e6;
    border: 1px solid #333a44;
    border-radius: 4px;
    padding: 8px 10px;
    text-align: left;
    font-size: 13px;
}
QPushButton:hover { background-color: #2a3038; border-color: #4a5560; }
QPushButton:checked { background-color: #2d5f6b; border-color: #4fb3c9; color: white; font-weight: 600; }
QMessageBox { background-color: #1b1f26; }
"""

# Poll faster than the target display rate so polling itself never becomes
# the bottleneck; the "drop, don't queue" behavior lives in FrameGrabber.
POLL_INTERVAL_MS = 15
FPS_WINDOW = 30

# Landmarks below this visibility are considered unreliable and skipped.
LANDMARK_VISIBILITY_THRESHOLD = 0.5

# Debug aid from milestone 2: draw raw MediaPipe dots/lines instead of the
# anatomical bone overlay, to sanity-check landmark tracking in isolation.
SHOW_RAW_LANDMARKS = False

# Above this mean core-landmark visibility, the overlay is shown as fully
# confident. Between this and core.pose.PRESENCE_VISIBILITY_THRESHOLD it's
# still rendered but flagged as approximate; below that it isn't rendered
# at all (design doc section 6, rules 4 and 5).
CONFIDENCE_WARN_THRESHOLD = 0.75

SCREENSHOT_DIR = Path("screenshots")
RECORDING_DIR = Path("recordings")
RECORDING_FOURCC = "mp4v"
STATUS_MESSAGE_TIMEOUT_MS = 3000


class MainWindow(QMainWindow):
    def __init__(self, source: int | str = 0) -> None:
        super().__init__()
        self.setWindowTitle("OsteoVision — Educational Anatomy Visualization")
        self.resize(1280, 800)

        self._video_label = QLabel("Waiting for camera...")
        self._video_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._video_label.setStyleSheet("background-color: black; color: white; font-size: 16px;")
        self._video_label.setMinimumSize(640, 480)

        self._region_panel = RegionPanel()
        self._region_panel.setFixedWidth(220)
        self._region_panel.region_selected.connect(self._on_region_selected)

        central = QWidget()
        layout = QHBoxLayout(central)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(self._video_label, stretch=1)
        layout.addWidget(self._region_panel)
        self.setCentralWidget(central)

        status_bar = QStatusBar()
        self.setStatusBar(status_bar)
        self._confidence_label = QLabel("Waiting for subject")
        self._confidence_label.setStyleSheet("color: rgb(200, 200, 200);")
        status_bar.addPermanentWidget(self._confidence_label)
        self._fps_label = QLabel("FPS: --")
        status_bar.addPermanentWidget(self._fps_label)

        self._grabber = FrameGrabber(source)
        self._last_frame_id: float = -1.0
        self._fps_samples: list[float] = []
        self._last_display_time = time.monotonic()

        self._pose_worker: PoseWorker | None = None
        self._smoother = LandmarkSmoother()
        self._was_present = False
        self._skeleton_builder: SkeletonBuilder | None = None
        self._bone_layer: BoneLayer | None = None
        self._labeller = Labeller()
        self._focus_region: str | None = None
        self._xray_mode = False
        self._labels_enabled = True
        self._frozen = False
        self._last_rendered_frame: np.ndarray | None = None
        self._video_writer: cv2.VideoWriter | None = None

        self._timer = QTimer(self)
        self._timer.timeout.connect(self._on_tick)

        self._start_capture()
        self._start_pose()

    def _start_capture(self) -> None:
        try:
            self._grabber.start()
        except CaptureError as exc:
            QMessageBox.critical(self, "Camera error", str(exc))
            self._video_label.setText(str(exc))
            return
        self._timer.start(POLL_INTERVAL_MS)

    def _start_pose(self) -> None:
        try:
            estimator = PoseEstimator()
        except ModelNotFoundError as exc:
            QMessageBox.critical(self, "Model missing", str(exc))
            return
        self._pose_worker = PoseWorker(self._grabber, estimator)
        self._pose_worker.start()

    def _on_tick(self) -> None:
        if self._frozen:
            return  # design doc section 8, mode 5: hold the last good frame
        frame, timestamp_ms = self._grabber.latest()
        if frame is None:
            return
        if timestamp_ms == self._last_frame_id:
            return  # no new frame since the last poll
        self._last_frame_id = timestamp_ms

        self._update_fps()
        self._render(frame)

    def _update_fps(self) -> None:
        now = time.monotonic()
        dt = now - self._last_display_time
        self._last_display_time = now
        if dt <= 0:
            return
        self._fps_samples.append(1.0 / dt)
        if len(self._fps_samples) > FPS_WINDOW:
            self._fps_samples.pop(0)
        avg_fps = sum(self._fps_samples) / len(self._fps_samples)
        self._fps_label.setText(f"FPS: {avg_fps:.1f}")

    def _render(self, frame_bgr: np.ndarray) -> None:
        self._draw_pose_overlay(frame_bgr)
        self._draw_scope_disclaimer(frame_bgr)
        self._last_rendered_frame = frame_bgr
        if self._video_writer is not None:
            self._video_writer.write(frame_bgr)

        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        h, w, ch = frame_rgb.shape
        image = QImage(frame_rgb.data, w, h, ch * w, QImage.Format.Format_RGB888)
        pixmap = QPixmap.fromImage(image).scaled(
            self._video_label.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self._video_label.setPixmap(pixmap)

    def _draw_pose_overlay(self, frame_bgr: np.ndarray) -> None:
        if self._pose_worker is None:
            return
        result = self._pose_worker.latest_result()
        if result is None or result.landmarks is None or not result.is_present:
            # No reliable detection: reset filter state so a person who
            # re-enters frame isn't smoothed toward their old position,
            # and draw nothing rather than a phantom skeleton (design
            # doc section 6, rule 5) -- just the clean feed plus a status
            # message.
            if self._was_present:
                self._smoother.reset()
            self._was_present = False
            self._confidence_label.setText("Waiting for subject")
            self._confidence_label.setStyleSheet("color: rgb(200, 200, 200);")
            self._draw_waiting_banner(frame_bgr)
            return
        self._was_present = True

        confidence = mean_visibility(result.landmarks, CORE_LANDMARK_INDICES)
        if confidence < CONFIDENCE_WARN_THRESHOLD:
            self._confidence_label.setText("Pose uncertain -- overlay approximate")
            self._confidence_label.setStyleSheet("color: rgb(240, 180, 60);")
        else:
            self._confidence_label.setText(f"Confidence: {confidence * 100:.0f}%")
            self._confidence_label.setStyleSheet("color: rgb(100, 220, 100);")

        h, w = frame_bgr.shape[:2]
        landmarks = result.landmarks
        smoothed = self._smoother.smooth(landmarks, result.timestamp_ms / 1000.0)

        if SHOW_RAW_LANDMARKS:
            self._draw_raw_landmarks(frame_bgr, landmarks, smoothed, w, h)
        else:
            self._draw_bones(frame_bgr, landmarks, smoothed, w, h, result.segmentation_mask)

    def _draw_scope_disclaimer(self, frame_bgr: np.ndarray) -> None:
        """Burns the scope disclaimer into the frame itself (not just the
        UI chrome) so it survives into screenshots and recordings too --
        design doc section 1: "No clinical claims may be made.\""""
        text = theme.SCOPE_DISCLAIMER
        h, w = frame_bgr.shape[:2]
        font, font_scale, thickness = cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1
        (text_w, text_h), _ = cv2.getTextSize(text, font, font_scale, thickness)
        x, y = w - text_w - 14, h - 12

        overlay = frame_bgr.copy()
        cv2.rectangle(overlay, (x - 8, y - text_h - 8), (w - 4, y + 6), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.45, frame_bgr, 0.55, 0, dst=frame_bgr)
        cv2.putText(frame_bgr, text, (x, y), font, font_scale, (220, 220, 220), thickness, cv2.LINE_AA)

    def _draw_waiting_banner(self, frame_bgr: np.ndarray) -> None:
        text = "Waiting for subject"
        origin = (24, frame_bgr.shape[0] - 24)
        cv2.putText(frame_bgr, text, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(frame_bgr, text, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.7, (230, 230, 230), 1, cv2.LINE_AA)

    def _draw_raw_landmarks(self, frame_bgr, landmarks, smoothed, w, h) -> None:
        def is_visible(idx: int) -> bool:
            return landmarks[idx].visibility >= LANDMARK_VISIBILITY_THRESHOLD

        def px(idx: int) -> tuple[int, int]:
            sx, sy, _ = smoothed[idx]
            return int(sx * w), int(sy * h)

        for a, b in POSE_CONNECTIONS:
            if is_visible(a) and is_visible(b):
                cv2.line(frame_bgr, px(a), px(b), (80, 220, 80), 2, cv2.LINE_AA)

        for idx in range(len(landmarks)):
            if is_visible(idx):
                cv2.circle(frame_bgr, px(idx), 4, (40, 160, 255), -1, cv2.LINE_AA)

    def _draw_bones(self, frame_bgr, landmarks, smoothed, w, h, segmentation_mask) -> None:
        if self._skeleton_builder is None or self._bone_layer is None or self._bone_layer.width != w or self._bone_layer.height != h:
            self._skeleton_builder = SkeletonBuilder(w, h)
            self._bone_layer = BoneLayer(w, h)

        bones = self._skeleton_builder.build(landmarks, smoothed)
        bones = suppress_when_turned(bones, landmarks)
        apply_region_focus(bones, self._focus_region)

        placed_labels = (
            self._labeller.update(bones, w, h, focus_group=self._focus_region) if self._labels_enabled else []
        )
        layer_bgra = self._bone_layer.render(bones, placed_labels)

        if self._xray_mode and segmentation_mask is not None:
            xrayed = apply_xray_background(frame_bgr, segmentation_mask)
            frame_bgr[:] = xrayed
            add_bone_glow(frame_bgr, layer_bgra)
        composite_bgra_over_bgr(frame_bgr, layer_bgra)

    def _on_region_selected(self, region) -> None:
        self._focus_region = region

    def _take_screenshot(self) -> None:
        if self._last_rendered_frame is None:
            return
        SCREENSHOT_DIR.mkdir(parents=True, exist_ok=True)
        filename = SCREENSHOT_DIR / f"osteovision_{datetime.now():%Y%m%d_%H%M%S}.png"
        cv2.imwrite(str(filename), self._last_rendered_frame)
        self.statusBar().showMessage(f"Saved {filename}", STATUS_MESSAGE_TIMEOUT_MS)

    def _toggle_recording(self) -> None:
        if self._video_writer is not None:
            self._video_writer.release()
            self._video_writer = None
            self.statusBar().showMessage("Recording stopped", STATUS_MESSAGE_TIMEOUT_MS)
            return

        if self._last_rendered_frame is None:
            return
        RECORDING_DIR.mkdir(parents=True, exist_ok=True)
        filename = RECORDING_DIR / f"osteovision_{datetime.now():%Y%m%d_%H%M%S}.mp4"
        h, w = self._last_rendered_frame.shape[:2]
        fourcc = cv2.VideoWriter_fourcc(*RECORDING_FOURCC)
        fps = self._fps_samples[-1] if self._fps_samples else 25.0
        self._video_writer = cv2.VideoWriter(str(filename), fourcc, max(fps, 1.0), (w, h))
        self.statusBar().showMessage(f"Recording to {filename}", STATUS_MESSAGE_TIMEOUT_MS)

    def keyPressEvent(self, event) -> None:  # noqa: N802 (Qt override)
        key = event.key()
        if key == Qt.Key.Key_X:
            self._xray_mode = not self._xray_mode
        elif key == Qt.Key.Key_L:
            self._labels_enabled = not self._labels_enabled
        elif key == Qt.Key.Key_Space:
            self._frozen = not self._frozen
        elif key == Qt.Key.Key_S:
            self._take_screenshot()
        elif key == Qt.Key.Key_R:
            self._toggle_recording()
        else:
            super().keyPressEvent(event)

    def closeEvent(self, event) -> None:  # noqa: N802 (Qt override)
        self._timer.stop()
        self._grabber.stop()
        if self._pose_worker is not None:
            self._pose_worker.stop()
        if self._video_writer is not None:
            self._video_writer.release()
        super().closeEvent(event)
