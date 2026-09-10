"""Rotation controller (Phase 4, DECISIONS D6): arcball hybrid.

On gesture activation, an anchor is recorded (palm position + hand roll).
While the gesture stays ACTIVE, hand displacement from the anchor maps to
world-space rotation deltas:

    dx (hand right/left)  → rotation about the view Y axis
    dy (hand up/down)     → rotation about the view X axis
    roll (hand tilt)      → rotation about the view Z axis (secondary)

All math is relative to the anchor (no absolute mapping) — combined with the
anchor-freeze-on-release rule (invariant 3), the object never jumps: stop
hand ⇒ rotation stops, release ⇒ frozen, re-grab ⇒ new anchor.

Hand roll = angle of the wrist→middle-MCP palm vector; it is stable to
~±0.5° on a still hand (measured 2026-09-09) and complements the 2D
displacement feel (pure displacement feels flat, pure orientation is
unstable around the palm normal — hence the hybrid, D6).
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import numpy as np

from config import settings
from vision.frame import HandFrame, Landmark


def palm_position(hand: HandFrame) -> np.ndarray:
    """Hand centroid over wrist + the four finger MCP joints (xy)."""
    idx = [Landmark.WRIST, Landmark.INDEX_MCP, Landmark.MIDDLE_MCP,
           Landmark.RING_MCP, Landmark.PINKY_MCP]
    return hand.landmarks[idx, :2].mean(axis=0)


def hand_roll(hand: HandFrame) -> float:
    """Palm-vector angle in radians: atan2 of wrist→middle-MCP (xy plane)."""
    v = hand.landmarks[Landmark.MIDDLE_MCP, :2] - hand.landmarks[Landmark.WRIST, :2]
    return math.atan2(float(v[1]), float(v[0]))


class RotationController:
    """Anchor-relative rotation deltas (radians) from filtered hand motion."""

    def __init__(self,
                 sensitivity: float = None,
                 roll_sensitivity: float = None):
        self.sensitivity = (
            settings.ROTATION_SENSITIVITY if sensitivity is None else sensitivity
        )
        self.roll_sensitivity = (
            settings.ROTATION_ROLL_SENSITIVITY if roll_sensitivity is None
            else roll_sensitivity
        )
        self._anchor_pos: Optional[np.ndarray] = None
        self._anchor_roll: Optional[float] = None

    @property
    def active(self) -> bool:
        return self._anchor_pos is not None

    def start(self, hand: HandFrame) -> None:
        """(Re-)anchor on gesture activation; object state persists (inv 3)."""
        self._anchor_pos = palm_position(hand)
        self._anchor_roll = hand_roll(hand)

    def stop(self) -> None:
        """Release: keep everything as-is; next activation takes a new anchor."""
        self._anchor_pos = None
        self._anchor_roll = None

    def update(self, hand: HandFrame) -> Tuple[float, float, float]:
        """Rotation delta (rx, ry, rz) in radians since the anchor.

        Sign conventions (view space: x right, y up, camera looks +z):
        - hand right (+x) rotates the object about Y (like spinning a globe)
        - hand up (+y) rotates about X
        - roll (CCW tilt) rotates about Z

        Dead zone (JITTER_DESIGN §2, "object sees ≈ zero delta"): while the
        palm stays within ROTATION_DEAD_ZONE of the anchor the output is
        zeroed and the anchor slow-follows the palm (rate
        ROTATION_DEAD_ZONE_REANCHOR) — a near-static hand rotates nothing,
        and real slow drift is absorbed by the anchor instead of
        accumulating into a jump on the next deliberate move.
        """
        if self._anchor_pos is None:
            return (0.0, 0.0, 0.0)
        palm = palm_position(hand)
        delta = palm - self._anchor_pos

        radius = float(np.linalg.norm(delta))
        if radius <= settings.ROTATION_DEAD_ZONE:
            # still: zero output; anchor slowly follows real drift
            self._anchor_pos += delta * settings.ROTATION_DEAD_ZONE_REANCHOR
            self._anchor_roll = (
                self._anchor_roll
                + _wrap_angle(hand_roll(hand) - self._anchor_roll)
                * settings.ROTATION_DEAD_ZONE_REANCHOR
            )
            return (0.0, 0.0, 0.0)

        roll_delta = _wrap_angle(hand_roll(hand) - self._anchor_roll)
        return (
            delta[1] * self.sensitivity,                 # rx: hand up/down
            -delta[0] * self.sensitivity,                # ry: hand right/left
            roll_delta * self.roll_sensitivity,          # rz: hand roll
        )


def _wrap_angle(a: float) -> float:
    """Wrap to (-π, π] so a slightly-crossed ±π boundary doesn't spin 2π."""
    while a > math.pi:
        a -= 2.0 * math.pi
    while a <= -math.pi:
        a += 2.0 * math.pi
    return a