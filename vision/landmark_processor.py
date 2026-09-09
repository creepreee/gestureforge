"""Landmark processing: normalize MediaPipe output to Y-up view space (T1.4).

MediaPipe gives normalized [0,1] image coords with y pointing **down** and
z as relative depth. We convert once, here, so every downstream stage works in
one consistent space (SPECS.md, "Coordinate conventions"):

    x' = x*2 - 1        # centered, right
    y' = (1 - y)*2 - 1  # flipped to Y-up, centered
    z' = z * 2          # same relative-depth scale, centered at 0

The hand bounding-box diagonal (`hand_scale`) makes every threshold
scale-invariant (DECISIONS D8): the same constants work near and far from the
camera.
"""

from __future__ import annotations

import numpy as np

from vision.frame import Landmark


def mp_to_view_space(landmarks: np.ndarray) -> np.ndarray:
    """Convert (21, 3) MediaPipe normalized coords to Y-up view space.

    Args:
        landmarks: array of MediaPipe normalized landmarks, x/y in [0, 1],
            y down; z relative depth.

    Returns:
        (21, 3) float32 view-space coords: x right, y up, centered on frame.
    """
    pts = np.asarray(landmarks, dtype=np.float32)
    out = np.empty_like(pts)
    out[..., 0] = pts[..., 0] * 2.0 - 1.0
    out[..., 1] = (1.0 - pts[..., 1]) * 2.0 - 1.0
    out[..., 2] = pts[..., 2] * 2.0
    return out


def hand_scale(landmarks_view: np.ndarray) -> float:
    """Bounding-box diagonal of a hand in view space (>= epsilon).

    Used as the denominator for scale-invariant thresholds (pinch distance,
    velocity gates). Uses x/y extent only: MediaPipe z is relative depth and
    does not carry reliable metric scale.
    """
    pts = np.asarray(landmarks_view, dtype=np.float32)
    mins = pts[:, :2].min(axis=0)
    maxs = pts[:, :2].max(axis=0)
    diag = float(np.linalg.norm(maxs - mins))
    return max(diag, 1e-6)


def palm_center(landmarks_view: np.ndarray) -> np.ndarray:
    """Midpoint of the wrist and middle-finger MCP — a stable hand reference."""
    pts = np.asarray(landmarks_view, dtype=np.float32)
    return (pts[Landmark.WRIST] + pts[Landmark.MIDDLE_MCP]) / 2.0


def handedness_is_mirrored(image_is_mirrored: bool) -> bool:
    """MediaPipe reports handedness for a *mirrored* image by default.

    With `flip_horizontally=False` on a raw webcam feed, a physical right hand
    appears as "Left" in the result. Callers that display a mirrored preview
    should pass True so labels match what the user sees.
    """
    return image_is_mirrored
