"""Unit tests for the Phase 4 rotation controller (D6 arcball hybrid)."""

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
    assert abs(hand_roll(hand) - math.atan2(v[1], v[0])) < 1e-6


def test_no_delta_before_anchor():
    ctrl = RotationController()
    assert not ctrl.active
    assert ctrl.update(moved_hand(dx=0.3)) == (0.0, 0.0, 0.0)


def test_displacement_maps_to_rotation_deltas():
    ctrl = RotationController()
    ctrl.start(moved_hand())
    assert ctrl.active
    # hand moved right 0.1 → negative rotation about Y (globe spin)
    rx, ry, rz = ctrl.update(moved_hand(dx=0.1))
    assert abs(ry - (-0.1 * settings.ROTATION_SENSITIVITY)) < 1e-6
    assert rx == 0.0
    # hand moved up 0.2 → positive rotation about X
    rx, ry, rz = ctrl.update(moved_hand(dy=0.2))
    assert abs(rx - 0.2 * settings.ROTATION_SENSITIVITY) < 1e-6


def test_roll_maps_to_z_delta():
    ctrl = RotationController()
    base = moved_hand()
    ctrl.start(base)
    # rotate the whole hand 30° around the wrist
    hand = moved_hand()
    lm = hand.landmarks
    theta = math.radians(30)
    rel = lm[:, :2] - lm[0, :2]
    rot = np.array([[math.cos(theta), -math.sin(theta)],
                    [math.sin(theta), math.cos(theta)]])
    lm[:, :2] = rel @ rot.T + lm[0, :2]
    hand.landmarks = lm
    rx, ry, rz = ctrl.update(hand)
    assert abs(rz - math.radians(30) * settings.ROTATION_ROLL_SENSITIVITY) < 1e-6


def test_near_static_hand_rotates_nothing():
    """Regression (2026-09-09 live test): a near-static hand still rotated
    the object — the filter's dead zone slow-follows drift instead of
    zeroing it. The controller dead zone must zero output for palm motion
    within ROTATION_DEAD_ZONE of the anchor, and the anchor must absorb
    slow drift (no jump when a deliberate move eventually starts)."""
    ctrl = RotationController()
    ctrl.start(moved_hand())
    # tiny drifts around the anchor (well inside the dead zone)
    for d in (0.005, -0.004, 0.006, -0.005, 0.003):
        assert ctrl.update(moved_hand(dx=d)) == (0.0, 0.0, 0.0)
        assert ctrl.update(moved_hand(dy=d * 0.5)) == (0.0, 0.0, 0.0)
    # a deliberate move well outside the zone still rotates
    rx, ry, rz = ctrl.update(moved_hand(dx=0.15))
    assert abs(ry) > 0.05


def test_stop_freezes_and_reanchor_takes_new_anchor():
    ctrl = RotationController()
    ctrl.start(moved_hand())
    ctrl.update(moved_hand(dx=0.15))
    ctrl.stop()
    assert not ctrl.active
    assert ctrl.update(moved_hand(dx=0.5)) == (0.0, 0.0, 0.0)
    # re-anchor at the new (far) position: first delta is zero again — no jump
    ctrl.start(moved_hand(dx=0.5))
    assert ctrl.update(moved_hand(dx=0.5)) == (0.0, 0.0, 0.0)
    # and relative motion resumes from there
    rx, ry, rz = ctrl.update(moved_hand(dx=0.6))
    assert abs(ry - (-0.1 * settings.ROTATION_SENSITIVITY)) < 1e-6
