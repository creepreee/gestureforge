"""Unit tests for the Phase 4 rotation controller (D6 arcball hybrid).

Semantics corrected 2026-09-09 after the first live Blender test: the
add-on ACCUMULATES received deltas, so the controller must emit per-frame
INCREMENTS of palm displacement — absolute displacement-from-anchor made
the object spin at full speed forever while the fist sat still off-anchor.
With increments: hand moves → object rotates; hand stops → object stops
(JITTER_DESIGN §7).
"""

import math

import numpy as np

from config import settings
from interaction.rotation_controller import (
    RotationController,
    hand_roll,
    palm_position,
)
from tests.test_gestures import make_hand


def moved_hand(dx=0.0, dy=0.0, base=None):
    """Synthetic hand shifted by (dx, dy) from the neutral pose."""
    hand = make_hand(extended=("index", "middle"), pinch=None) if base is None else base
    out = hand.landmarks.copy()
    out[:, 0] += dx
    out[:, 1] += dy
    hand.landmarks = out
    return hand


def test_palm_position_is_centroid():
    hand = make_hand(pinch=None)
    idx = [0, 5, 9, 13, 17]
    expected = hand.landmarks[idx, :2].mean(axis=0)
    assert np.allclose(palm_position(hand), expected)


def test_hand_roll_angle():
    hand = make_hand(pinch=None)
    v = hand.landmarks[9, :2] - hand.landmarks[0, :2]   # wrist → middle MCP
    assert abs(hand_roll(hand) - math.atan2(v[1], v[0])) < 1e-5


def test_no_delta_before_anchor():
    ctrl = RotationController()
    assert not ctrl.active
    assert ctrl.update(moved_hand(dx=0.3)) == (0.0, 0.0, 0.0)


def test_per_frame_increment_not_absolute_displacement():
    """THE regression: holding the fist still off-anchor must NOT spin the
    object. Displacement from anchor stayed 0.1 for 20 frames → absolute
    semantics re-applied the same rotation 20x (runaway). Increment
    semantics: only the first moving frame rotates; still frames emit 0."""
    ctrl = RotationController()
    ctrl.start(moved_hand())
    # one frame of motion: 0.1 right (clamped: 0.1*3.0 = 0.3 > 0.2 max)
    rx, ry, rz = ctrl.update(moved_hand(dx=0.1))
    assert abs(abs(ry) - settings.ROTATION_MAX_DELTA) < 1e-5
    # then the fist holds still at that offset for 20 frames: all zeros
    for _ in range(20):
        assert ctrl.update(moved_hand(dx=0.1)) == (0.0, 0.0, 0.0)


def test_displacement_maps_to_rotation_deltas():
    ctrl = RotationController()
    ctrl.start(moved_hand())
    # move right 0.1 in one frame → negative rotation about Y (globe spin),
    # clamped at ROTATION_MAX_DELTA (0.1 * 3.0 = 0.3 > 0.2)
    rx, ry, rz = ctrl.update(moved_hand(dx=0.1))
    assert abs(abs(ry) - settings.ROTATION_MAX_DELTA) < 1e-5
    assert abs(rx) < 1e-9
    # move up 0.05 in one frame → positive rotation about X (below clamp:
    # 0.05 * 3.0 = 0.15 < 0.2); hand up is −y in image coords → +rx
    rx, ry, rz = ctrl.update(moved_hand(dy=-0.05))
    assert abs(rx - 0.05 * settings.ROTATION_SENSITIVITY) < 1e-5


def test_hand_stop_means_object_stop():
    """JITTER_DESIGN §7: stop hand ⇒ object stops (no residual deltas)."""
    ctrl = RotationController()
    ctrl.start(moved_hand())
    ctrl.update(moved_hand(dx=0.05))
    ctrl.update(moved_hand(dx=0.10))
    # hand parked at dx=0.10: every subsequent frame contributes nothing
    for _ in range(10):
        assert ctrl.update(moved_hand(dx=0.10)) == (0.0, 0.0, 0.0)


def test_delta_clamped_per_frame():
    """A tracking glitch (huge jump) can never fling the object."""
    ctrl = RotationController()
    ctrl.start(moved_hand())
    rx, ry, rz = ctrl.update(moved_hand(dx=1.0))   # insane 1-unit jump
    m = settings.ROTATION_MAX_DELTA
    assert abs(abs(ry) - m) < 1e-5                  # clamped, not 1.0 * sens
    assert abs(rx) < 1e-9


def test_roll_maps_to_z_delta():
    ctrl = RotationController()
    base = moved_hand()
    ctrl.start(base)
    # rotate the whole hand 30° around the wrist in one frame
    hand = moved_hand()
    lm = hand.landmarks
    theta = math.radians(10)
    rel = lm[:, :2] - lm[0, :2]
    rot = np.array([[math.cos(theta), -math.sin(theta)],
                    [math.sin(theta), math.cos(theta)]])
    lm[:, :2] = rel @ rot.T + lm[0, :2]
    hand.landmarks = lm
    rx, ry, rz = ctrl.update(hand)
    # d_roll = +10° (image coords); calibrated live 2026-09-12: rz = +d_roll
    # matched on-screen behavior (user confirmed L/R, then flipped U/D+roll)
    assert abs(rz - math.radians(10) * settings.ROTATION_ROLL_SENSITIVITY) < 1e-5


def test_stop_freezes_and_reanchor_takes_new_anchor():
    ctrl = RotationController()
    ctrl.start(moved_hand())
    ctrl.update(moved_hand(dx=0.15))
    ctrl.stop()
    assert not ctrl.active
    assert ctrl.update(moved_hand(dx=0.5)) == (0.0, 0.0, 0.0)
    # re-anchor at the new (far) position: first frame after re-anchor emits
    # nothing — grabbing the object never jerks it (invariant 3)
    ctrl.start(moved_hand(dx=0.5))
    assert ctrl.update(moved_hand(dx=0.5)) == (0.0, 0.0, 0.0)
    # and relative motion resumes from there (0.1 * 3.0 clamps to 0.2)
    rx, ry, rz = ctrl.update(moved_hand(dx=0.6))
    assert abs(abs(ry) - settings.ROTATION_MAX_DELTA) < 1e-5