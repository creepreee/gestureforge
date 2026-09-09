"""Debug visualizer: OpenCV overlay (T1.6 + T2.7 + T3.x).

Draws landmarks, FPS, confidence, handedness, hand scale, and the live
gesture state ("gesture notice", Phase 3). Phase 2 adds the raw-vs-filtered
overlay: filtered landmarks solid, raw dimmed, toggle with the 'f' key (the
Frame carries both slots side by side — ARCHITECTURE invariant 1).
"""

from __future__ import annotations

from typing import Optional

import cv2
import numpy as np

from config import settings
from gestures.gesture_engine import GestureState
from vision.frame import Confidence, Frame, Landmark

# MediaPipe hand skeleton connections (landmark index pairs).
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),          # thumb
    (0, 5), (5, 6), (6, 7), (7, 8),          # index
    (5, 9), (9, 10), (10, 11), (11, 12),     # middle
    (9, 13), (13, 14), (14, 15), (15, 16),   # ring
    (13, 17), (17, 18), (18, 19), (19, 20),  # pinky
    (0, 17),                                 # palm base
]

CONF_COLORS = {
    Confidence.HIGH: (80, 220, 80),      # green
    Confidence.MEDIUM: (0, 200, 240),    # amber-ish
    Confidence.LOW: (0, 120, 255),       # orange
    Confidence.NONE: (80, 80, 80),       # gray
}


def _to_pixel(view_xy, width: int, height: int):
    """View space [-1,1] → pixel coords for drawing."""
    x = int((view_xy[0] + 1.0) * 0.5 * width)
    y = int((1.0 - view_xy[1]) * 0.5 * height)  # invert back to image y-down
    return x, y


class Visualizer:
    """OpenCV overlay window for the vision loop."""

    WINDOW_NAME = "GestureForge — Phase 3 gestures (f: raw/filter toggle)"

    def __init__(self, show: bool = True):
        self.show = show
        self.show_filtered = True  # 'f' toggles raw vs filtered overlay
        if show:
            cv2.namedWindow(self.WINDOW_NAME, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(self.WINDOW_NAME, settings.CAMERA_WIDTH, settings.CAMERA_HEIGHT)

    def draw(
        self,
        frame_bgr: np.ndarray,
        frame: Optional[Frame],
        fps: float,
        capture_ms: float = 0.0,
        detect_ms: float = 0.0,
        show_filtered: bool = True,
        gestures: Optional[dict] = None,
    ) -> np.ndarray:
        """Annotate a camera frame with the pipeline state. Returns a copy."""
        if not self.show:
            return frame_bgr
        canvas = frame_bgr.copy()
        height, width = canvas.shape[:2]

        if frame is not None:
            color = CONF_COLORS.get(frame.confidence, (255, 255, 255))
            if show_filtered:
                # Raw landmarks first, dimmed; filtered on top, solid.
                for hand, fhand in zip(frame.hands, frame.filtered_hands or []):
                    self._draw_hand(
                        canvas, hand.landmarks, width, height,
                        color=(160, 160, 160), thickness=1,
                    )
                for fhand in frame.filtered_hands or []:
                    self._draw_hand(canvas, fhand.landmarks, width, height, color)
            else:
                for hand in frame.hands:
                    self._draw_hand(canvas, hand.landmarks, width, height, color)

            for hand in frame.hands:
                pts = [_to_pixel(lm, width, height) for lm in hand.landmarks[:, :2]]
                label = f"{hand.handedness} {hand.score:.2f} s={hand.hand_scale:.3f}"
                wrist = pts[Landmark.WRIST]
                cv2.putText(
                    canvas, label, (wrist[0] - 40, wrist[1] + 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA,
                )

        hud_lines = [
            f"FPS: {fps:5.1f}",
            f"hands: {len(frame.hands) if frame else 0}"
            f"  conf: {frame.confidence.name if frame else 'NONE'}"
            f"  [{'filtered' if show_filtered else 'raw'} — f to toggle]",
            f"capture: {capture_ms:.1f} ms  detect: {detect_ms:.1f} ms",
        ]
        y = 28
        for line in hud_lines:
            cv2.putText(
                canvas, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (255, 255, 255), 2, cv2.LINE_AA,
            )
            y += 26

        # Gesture notice (Phase 3): ACTIVE gestures bold green, transitional
        # states dimmed, IDLE hidden.
        if gestures:
            for name in sorted(gestures):
                state = gestures[name]
                if state is GestureState.IDLE:
                    continue
                if state is GestureState.ACTIVE:
                    text, color, thick = f"{name}: ACTIVE", (80, 220, 80), 2
                else:
                    text, color, thick = (
                        f"{name}: {state.value}", (200, 200, 200), 1
                    )
                cv2.putText(
                    canvas, text, (12, y), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, color, thick, cv2.LINE_AA,
                )
                y += 26

        return canvas

    def _draw_hand(self, canvas, landmarks, width, height, color, thickness=2):
        """Draw one hand's skeleton + joints (shared by raw/filtered passes)."""
        pts = [_to_pixel(lm, width, height) for lm in landmarks[:, :2]]
        for a, b in HAND_CONNECTIONS:
            cv2.line(canvas, pts[a], pts[b], color, thickness, cv2.LINE_AA)
        for idx, p in enumerate(pts):
            radius = 5 if idx in (
                Landmark.THUMB_TIP,
                Landmark.INDEX_TIP,
                Landmark.MIDDLE_TIP,
                Landmark.RING_TIP,
                Landmark.PINKY_TIP,
            ) else 3
            cv2.circle(canvas, p, radius, color, -1, cv2.LINE_AA)

    def show_frame(self, canvas: np.ndarray) -> bool:
        """Display and pump the window event loop. Returns False on 'q'.

        'f' toggles the raw-vs-filtered overlay.
        """
        if not self.show:
            return True
        cv2.imshow(self.WINDOW_NAME, canvas)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("f"):
            self.show_filtered = not self.show_filtered
        return key != ord("q")

    def close(self) -> None:
        if self.show:
            cv2.destroyWindow(self.WINDOW_NAME)
            cv2.waitKey(1)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
