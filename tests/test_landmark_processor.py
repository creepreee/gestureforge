"""Unit tests for landmark view-space conversion and hand-scale metrics (T1.8)."""

import numpy as np
import pytest

from vision import landmark_processor
from vision.frame import Landmark


def test_mp_to_view_space_corners():
    """[0,1] image space maps to [-1,1] view space; y flips."""
    # top-left (y=0 is image top → view y=+1)
    out = landmark_processor.mp_to_view_space(
        np.array([[0.0, 0.0, 0.0]], dtype=np.float32)
    )
    assert out[0, 0] == pytest.approx(-1.0)
    assert out[0, 1] == pytest.approx(1.0)

    # bottom-right (y=1 is image bottom → view y=-1)
    out = landmark_processor.mp_to_view_space(
        np.array([[1.0, 1.0, 0.0]], dtype=np.float32)
    )
    assert out[0, 0] == pytest.approx(1.0)
    assert out[0, 1] == pytest.approx(-1.0)


def test_mp_to_view_space_center():
    out = landmark_processor.mp_to_view_space(
        np.array([[0.5, 0.5, 0.5]], dtype=np.float32)
    )
    assert out[0, 0] == pytest.approx(0.0)
    assert out[0, 1] == pytest.approx(0.0)
    assert out[0, 2] == pytest.approx(1.0)


def test_mp_to_view_space_preserves_relative_geometry():
    """A horizontal image segment stays horizontal, with doubled length."""
    pts = np.array([[0.25, 0.5, 0.0], [0.75, 0.5, 0.0]], dtype=np.float32)
    out = landmark_processor.mp_to_view_space(pts)
    assert out[1, 0] - out[0, 0] == pytest.approx(1.0)  # 0.5*2
    assert out[0, 1] == pytest.approx(out[1, 1])


def test_hand_scale_bbox_diagonal():
    """hand_scale expects view-space coords: extents double vs image space."""
    pts = np.zeros((21, 3), dtype=np.float32)
    pts[:, 0] = np.linspace(-0.2, 0.2, 21)  # x extent 0.4 in view space
    pts[:, 1] = np.linspace(-0.1, 0.1, 21)  # y extent 0.2 in view space
    scale = landmark_processor.hand_scale(pts)
    assert scale == pytest.approx(np.hypot(0.4, 0.2), rel=1e-5)


def test_hand_scale_ignores_z():
    """z is relative depth — must not affect the x/y bounding box."""
    pts = np.zeros((21, 3), dtype=np.float32)
    pts[:, 2] = np.linspace(-0.5, 0.5, 21)
    assert landmark_processor.hand_scale(pts) == pytest.approx(0.0, abs=1e-6)


def test_hand_scale_floor():
    pts = np.zeros((21, 3), dtype=np.float32)
    assert landmark_processor.hand_scale(pts) >= 1e-6


def test_palm_center_is_wrist_mcp_midpoint():
    pts = np.zeros((21, 3), dtype=np.float32)
    pts[Landmark.WRIST] = (0.0, 0.0, 0.0)
    pts[Landmark.MIDDLE_MCP] = (2.0, 4.0, 0.0)
    center = landmark_processor.palm_center(pts)
    assert center[0] == pytest.approx(1.0)
    assert center[1] == pytest.approx(2.0)
