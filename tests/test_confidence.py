"""Unit tests for the visibility → confidence policy (T1.8).

Covers both paths: the primary visibility policy (when a mediapipe build
populates visibility) and the D9a geometric fallback (mediapipe 1.0.1 does
not — visibility arrives as NaN).
"""

import numpy as np
import pytest

from vision import confidence as confidence_mod
from vision.frame import Confidence, Landmark


# ------------------------------------------------------- primary path

def test_full_visibility_is_high():
    vis = [0.99] * 21
    hc = confidence_mod.hand_confidence(vis)
    assert hc.level == Confidence.HIGH
    assert hc.source == "visibility"


def test_medium_visibility_is_medium():
    vis = [0.65] * 21  # mean between MEDIUM (0.5) and HIGH (0.8) cutoffs
    hc = confidence_mod.hand_confidence(vis)
    assert hc.level == Confidence.MEDIUM


def test_low_mean_visibility_is_low():
    vis = [0.4] * 21  # mean below MEDIUM cutoff (0.5)
    hc = confidence_mod.hand_confidence(vis)
    assert hc.level == Confidence.LOW


def test_one_missing_landmark_caps_at_low():
    vis = [0.99] * 21
    vis[8] = 0.0  # index tip occluded
    hc = confidence_mod.hand_confidence(vis)
    assert hc.level == Confidence.LOW
    assert hc.missing_landmark_count == 1


def test_majority_missing_is_none():
    vis = [0.0] * 15 + [0.99] * 6
    hc = confidence_mod.hand_confidence(vis)
    assert hc.level == Confidence.NONE


def test_cutoffs_are_overridable():
    vis = [0.55] * 21
    default = confidence_mod.hand_confidence(vis)
    strict = confidence_mod.hand_confidence(
        vis, low_cutoff=0.4, medium_cutoff=0.9
    )
    assert default.level == Confidence.MEDIUM
    assert strict.level == Confidence.LOW


# ------------------------------------------------------- fallback (D9a)

def _rigid_hand(ratio: float = 1.0) -> np.ndarray:
    """Synthetic view-space hand with a controlled palm-basis ratio.

    Default ratio 1.0 matches the calibrated reference (wrist→index-MCP and
    wrist→middle-MCP are both ~one palm length; measured 1.013 live).
    """
    lm = np.zeros((21, 3), dtype=np.float32)
    lm[Landmark.WRIST] = (0.0, 0.0, 0.0)
    lm[Landmark.INDEX_MCP] = (0.4, 0.4, 0.0)      # length 0.566
    d_middle = 0.566 * ratio
    lm[Landmark.MIDDLE_MCP] = (0.0, d_middle, 0.0)
    return lm


def test_nan_visibility_uses_fallback_rigid_hand_is_high():
    vis = [np.nan] * 21
    hc = confidence_mod.hand_confidence(
        vis, landmarks_view=_rigid_hand(), handedness_score=0.99
    )
    assert hc.level == Confidence.HIGH
    assert hc.source == "geometric_fallback"


def test_fallback_deformed_hand_is_low():
    vis = [np.nan] * 21
    hc = confidence_mod.hand_confidence(
        vis, landmarks_view=_rigid_hand(ratio=1.5), handedness_score=0.99
    )
    assert hc.level == Confidence.LOW


def test_fallback_out_of_frame_landmarks_lower_confidence():
    vis = [np.nan] * 21
    lm = _rigid_hand()
    # Push most landmarks far out of frame (view |x|>1 ⇒ image x out of [0,1])
    lm[3:, 0] = 5.0
    hc = confidence_mod.hand_confidence(
        vis, landmarks_view=lm, handedness_score=0.99
    )
    assert hc.level == Confidence.NONE


def test_fallback_weak_handedness_score_is_medium():
    vis = [np.nan] * 21
    hc = confidence_mod.hand_confidence(
        vis, landmarks_view=_rigid_hand(), handedness_score=0.3
    )
    assert hc.level == Confidence.MEDIUM


def test_fallback_without_landmarks_is_low():
    hc = confidence_mod.hand_confidence([np.nan] * 21)
    assert hc.level == Confidence.LOW


def test_fallback_3d_rotation_keeps_high_confidence():
    """THE regression (2026-09-12): rigidly rotating the hand in 3D (palm
    tilt toward edge-on) must NOT read as deformation. The old 2D projected
    rigidity metric drifted 30-42% under tilt → LOW → frozen skeleton at
    ~60° of fist rotation. 3D lengths are rotation-stable."""
    vis = [np.nan] * 21
    lm = _rigid_hand()
    theta = np.radians(75)
    rot_y = np.array([
        [np.cos(theta), 0, np.sin(theta)],
        [0, 1, 0],
        [-np.sin(theta), 0, np.cos(theta)],
    ], dtype=np.float32)
    lm_tilted = lm @ rot_y.T
    hc = confidence_mod.hand_confidence(vis, landmarks_view=lm_tilted,
                                        handedness_score=0.99)
    assert hc.level == Confidence.HIGH


# ------------------------------------------------------- frame level

def test_frame_confidence_is_min_over_hands():
    high = confidence_mod.hand_confidence([0.99] * 21)
    low = confidence_mod.hand_confidence([0.4] * 21)
    assert confidence_mod.frame_confidence([high, low]) == Confidence.LOW
    assert confidence_mod.frame_confidence([]) == Confidence.NONE
