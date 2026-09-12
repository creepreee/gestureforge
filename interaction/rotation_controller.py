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
        self._last_pos: Optional[np.ndarray] = None
        self._last_roll: Optional[float] = None

    @property
    def active(self) -> bool:
        return self._anchor_pos is not None

    def start(self, hand: HandFrame) -> None:
        """(Re-)anchor on gesture activation; object state persists (inv 3)."""
        self._anchor_pos = palm_position(hand)
        self._anchor_roll = hand_roll(hand)
        self._last_pos = self._anchor_pos.copy()
        self._last_roll = self._anchor_roll

    def stop(self) -> None:
        """Release: keep everything as-is; next activation takes a new anchor."""
        self._anchor_pos = None
        self._anchor_roll = None
        self._last_pos = None
        self._last_roll = None

    def update(self, hand: HandFrame) -> Tuple[float, float, float]:
        """View-space rotation VECTOR (rx, ry, rz), radians, for THIS frame.

        The vector is expressed in the camera VIEW frame (x right, y up,
        z toward the viewer); image landmarks are y-down, which the sign
        choices below already absorb. The receiver converts it to world
        space via the viewport orientation (trackball semantics).

        Trackball mapping (live-calibrated 2026-09-12: L/R correct,
        U/D and roll were inverted → signs below are the empirical fix):
        - hand right (+x) → front face right → +rotation about view y
        - hand up (−y image) → front face up → +rotation about view x
        - visual CCW hand tilt → +rotation about view z (toward viewer)

        **Semantics (corrected live 2026-09-09):** the add-on ACCUMULATES
        every received delta, so this must return the per-frame INCREMENT
        of palm displacement — not displacement-from-anchor. Absolute
        displacement spun the object at full speed forever while the fist
        sat still off-anchor. With increments: hand moves → object rotates,
        hand stops → object stops (JITTER_DESIGN §7: stop hand ⇒ object
        stops).
        """
        if self._last_pos is None:
            return (0.0, 0.0, 0.0)
        palm = palm_position(hand)
        roll = hand_roll(hand)

        d_pos = palm - self._last_pos
        d_roll = _wrap_angle(roll - self._last_roll)

        self._last_pos = palm.copy()
        self._last_roll = roll

        rx = -d_pos[1] * self.sensitivity            # hand up → front up
        ry = d_pos[0] * self.sensitivity              # hand right → front right
        rz = d_roll * self.roll_sensitivity           # visual CCW tilt → +z_view

        # Clamp: a tracking glitch can never fling the object.
        m = settings.ROTATION_MAX_DELTA
        return (
            float(np.clip(rx, -m, m)),
            float(np.clip(ry, -m, m)),
            float(np.clip(rz, -m, m)),
        )


def _wrap_angle(a: float) -> float:
    """Wrap to (-π, π] so a slightly-crossed ±π boundary doesn't spin 2π."""
    while a > math.pi:
        a -= 2.0 * math.pi
    while a <= -math.pi:
        a += 2.0 * math.pi
    return a