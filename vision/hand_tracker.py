"""Hand tracker: MediaPipe Tasks HandLandmarker wrapper (T1.3).

Verified against mediapipe 1.0.1 (installed 2026-09-07) — the API differs from
older docs in ways that matter here:
  - `detect_for_video` is SYNCHRONOUS in 1.0.1: it returns the result directly
    (no LIVE_STREAM callback machinery needed for VIDEO mode).
  - `Image` is constructed directly: `Image(image_format, ndarray)`.
  - Result fields: `handedness`, `hand_landmarks`, `hand_world_landmarks`.

Drops late frames: VIDEO mode requires monotonically increasing timestamps, so
a frame whose timestamp is not strictly greater than the last processed one is
skipped (counted, not processed).
"""

from __future__ import annotations

import threading
import time
from typing import Optional

import cv2
import numpy as np

from config import settings
from vision.frame import Frame, HandFrame
from vision import landmark_processor


class HandTracker:
    """Wraps HandLandmarker (VIDEO mode, 2 hands) + OpenCV capture."""

    def __init__(self, camera_index: int = None, mirror: bool = True):
        import mediapipe as mp
        from mediapipe.tasks.python import vision
        from mediapipe.tasks.python.core.base_options import BaseOptions

        self.mirror = mirror
        self._dropped_late_frames = 0
        self._last_timestamp_ms = -1
        self._seq = 0

        self._mp = mp

        base_options = BaseOptions(model_asset_path=str(settings.MODEL_PATH))
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.VIDEO,
            num_hands=settings.NUM_HANDS,
            min_hand_detection_confidence=settings.MIN_HAND_DETECTION_CONFIDENCE,
            min_hand_presence_confidence=settings.MIN_HAND_PRESENCE_CONFIDENCE,
            min_tracking_confidence=settings.MIN_TRACKING_CONFIDENCE,
        )
        self._landmarker = vision.HandLandmarker.create_from_options(options)

        self._cap = cv2.VideoCapture(
            camera_index if camera_index is not None else settings.CAMERA_INDEX
        )
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, settings.CAMERA_WIDTH)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, settings.CAMERA_HEIGHT)
        self._cap.set(cv2.CAP_PROP_FPS, settings.CAMERA_FPS)
        if not self._cap.isOpened():
            self._landmarker.close()
            raise RuntimeError("Could not open camera")

        # Background capture thread (2026-09-08): grabs the next camera
        # frame while detection runs on the current one, so capture latency
        # (and part of the loop overhead) is hidden behind inference.
        # Started AFTER the capture device exists (a race here previously
        # killed the thread before it could ever read a frame).
        self._running = threading.Event()
        self._running.set()
        self._frame_lock = threading.Lock()
        self._latest_bgr: Optional[np.ndarray] = None
        self._capture_thread = threading.Thread(
            target=self._capture_loop, daemon=True, name="camera-capture"
        )
        self._capture_thread.start()

    # ------------------------------------------------------------------ camera

    @property
    def frame_width(self) -> int:
        return int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))

    @property
    def frame_height(self) -> int:
        return int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    def _capture_loop(self) -> None:
        """Dedicated reader thread: latest-wins frame slot (never blocks)."""
        while self._running.is_set():
            ok, frame_bgr = self._cap.read()
            if ok:
                with self._frame_lock:
                    self._latest_bgr = frame_bgr
            elif self._latest_bgr is not None:
                # Camera stopped delivering frames — stop spinning.
                self._running.clear()
                break

    def read_bgr(self) -> Optional[np.ndarray]:
        """Return the latest grabbed frame (OpenCV convention, BGR)."""
        with self._frame_lock:
            return self._latest_bgr

    # ---------------------------------------------------------------- tracking

    def process_frame(self, frame_bgr: np.ndarray):
        """Run detection on one BGR frame; return (Frame, display_bgr).

        `display_bgr` is the image the landmarks were computed in (mirrored
        if self.mirror) — callers must draw landmarks on it, never on the
        raw capture, or the skeleton appears mirrored (2026-09-08 fix).
        Returns None (dropped late frame) — same contract as before.
        """
        # Monotonic ms timestamp; VIDEO mode requires strictly increasing values.
        timestamp_ms = int(time.monotonic() * 1000)
        if timestamp_ms <= self._last_timestamp_ms:
            self._dropped_late_frames += 1
            return None
        self._last_timestamp_ms = timestamp_ms

        if self.mirror:
            frame_bgr = cv2.flip(frame_bgr, 1)

        # OpenCV delivers BGR; mediapipe SRGB means RGB. Feeding BGR labeled
        # SRGB swaps red/blue — skin turns blue and detection confidence
        # collapses (measured 0/76 vs 93%+ with correct order, 2026-09-08).
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_img = self._mp.Image(
            image_format=self._mp.ImageFormat.SRGB, data=frame_rgb
        )
        result = self._landmarker.detect_for_video(mp_img, timestamp_ms)

        hands = []
        for i, lm_list in enumerate(result.hand_landmarks):
            raw = np.array(
                [[lm.x, lm.y, lm.z] for lm in lm_list], dtype=np.float32
            )
            view = landmark_processor.mp_to_view_space(raw)
            handedness_list = result.handedness[i]
            top = handedness_list[0] if handedness_list else None
            # mediapipe 1.0.1 hand_landmarker does not populate visibility
            # (returns None); record NaN so the confidence policy can detect
            # unavailability and fall back (see DECISIONS.md D9a).
            visibility = np.array(
                [
                    lm.visibility if lm.visibility is not None else np.nan
                    for lm in lm_list
                ],
                dtype=np.float32,
            )
            hands.append(
                HandFrame(
                    landmarks=view,
                    visibility=visibility,
                    hand_scale=landmark_processor.hand_scale(view),
                    handedness=top.category_name if top else "Unknown",
                    score=top.score if top else 0.0,
                )
            )

        self._seq += 1
        return (
            Frame(
                seq=self._seq,
                timestamp_ms=timestamp_ms,
                hands=hands,
            ),
            frame_bgr,  # image the landmarks above were computed in
        )

    def close(self) -> None:
        self._running.clear()
        if self._capture_thread:
            self._capture_thread.join(timeout=1.0)
        self._landmarker.close()
        self._cap.release()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
