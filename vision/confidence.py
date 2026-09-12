"""Confidence policy: per-landmark visibility → frame confidence (T1.5).

Implements DECISIONS D9: HIGH → normal control; MEDIUM → stronger filtering;
LOW → freeze object state (HOLD); NONE → hold last state, re-anchor on
reacquisition.

**Deviation D9a (2026-09-07):** mediapipe 1.0.1's hand landmarker does not
populate `visibility` (returns `None` per landmark — verified empirically).
The primary visibility policy is therefore unavailable, and a documented
geometric fallback is used instead:

  - landmarks outside the frame ([0,1] image space) → "missing"
  - palm-basis rigidity: wrist→index-MCP vs wrist→middle-MCP distances are
    quasi-rigid; if their ratio deviates strongly from the calibrated
    reference, tracking quality is degrading
  - handedness classification score as a weak tracking-quality proxy

When a future mediapipe build populates visibility again, the primary path
re-activates automatically (NaN detection at runtime).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence

import numpy as np

from config import settings
from vision.frame import Confidence, Landmark


@dataclass
class HandConfidence:
    """Confidence assessment for one hand in one frame."""

    level: Confidence
    mean_visibility: float          # NaN when visibility unavailable
    missing_landmark_count: int     # out-of-frame (or visibility==0) landmarks
    rigidity_error: float           # palm-basis ratio deviation (fallback)
    source: str                     # "visibility" or "geometric_fallback"


def _palm_rigidity_error(landmarks: np.ndarray) -> float:
    """Relative deviation of the palm-basis rigidity ratio.

    Uses wrist→index-MCP and wrist→middle-MCP lengths in **3D** (x, y, z).
    Calibrated 2026-09-12: the original 2D (projected) metric confused palm
    TILT with deformation — foreshortening at ~60°+ rotated views changed the
    two projected lengths unequally (ratio drift up to 42%), which dropped
    confidence to LOW and froze the filtered skeleton mid-gesture. 3D lengths
    are far more rotation-stable; residual drift under extreme tilt is
    absorbed by the recalibrated thresholds (settings).
    """
    wrist = landmarks[Landmark.WRIST]
    index_mcp = landmarks[Landmark.INDEX_MCP]
    middle_mcp = landmarks[Landmark.MIDDLE_MCP]
    d_index = float(np.linalg.norm(index_mcp - wrist))
    d_middle = float(np.linalg.norm(middle_mcp - wrist))
    if d_index < 1e-6:
        return 1.0
    ratio = d_middle / d_index
    ref = settings.RIGIDITY_REFERENCE_RATIO
    return abs(ratio - ref) / ref


def hand_confidence(
    visibility: Sequence[float],
    landmarks_view: np.ndarray = None,
    handedness_score: float = None,
    low_cutoff: float = None,
    medium_cutoff: float = None,
) -> HandConfidence:
    """Aggregate tracking signals into a confidence level for one hand.

    Primary path (visibility available): mean-visibility buckets with a
    missing-landmark veto, as originally specced.

    Fallback path (visibility NaN/absent): geometric rigidity + out-of-frame
    count + handedness score.
    """
    if low_cutoff is None:
        low_cutoff = settings.CONF_LOW_CUTOFF
    if medium_cutoff is None:
        medium_cutoff = settings.CONF_MEDIUM_CUTOFF

    vis = np.asarray(visibility, dtype=np.float32)
    visibility_available = vis.size and not np.all(np.isnan(vis))

    if visibility_available:
        finite = vis[~np.isnan(vis)]
        missing = int(np.count_nonzero(finite <= 0.0))
        mean_v = float(np.nanmean(vis))
        if missing > len(vis) // 2:
            level = Confidence.NONE
        elif mean_v < medium_cutoff or missing > 0:
            level = Confidence.LOW
        elif mean_v < settings.CONF_HIGH_CUTOFF:
            level = Confidence.MEDIUM
        else:
            level = Confidence.HIGH
        return HandConfidence(
            level=level,
            mean_visibility=mean_v,
            missing_landmark_count=missing,
            rigidity_error=0.0,
            source="visibility",
        )

    # ---- geometric fallback (D9a) ----
    if landmarks_view is None:
        # Nothing to assess: treat as untrustworthy but present.
        return HandConfidence(
            level=Confidence.LOW,
            mean_visibility=float("nan"),
            missing_landmark_count=0,
            rigidity_error=0.0,
            source="geometric_fallback",
        )

    lm = np.asarray(landmarks_view, dtype=np.float32)
    # Out-of-frame check in *image* space: invert the view-space transform.
    img = np.empty((lm.shape[0], 2), dtype=np.float32)
    img[:, 0] = (lm[:, 0] + 1.0) / 2.0
    img[:, 1] = (1.0 - lm[:, 1]) / 2.0
    missing = int(
        np.count_nonzero((img[:, 0] < 0) | (img[:, 0] > 1)
                         | (img[:, 1] < 0) | (img[:, 1] > 1))
    )

    rigidity = _palm_rigidity_error(lm)

    if missing > len(lm) // 2:
        level = Confidence.NONE
    elif missing > 0 or rigidity > settings.RIGIDITY_ERROR_LOW:
        level = Confidence.LOW
    elif rigidity > settings.RIGIDITY_ERROR_MEDIUM:
        level = Confidence.MEDIUM
    elif (
        handedness_score is not None
        and handedness_score < settings.CONF_HIGH_CUTOFF
    ):
        level = Confidence.MEDIUM
    else:
        level = Confidence.HIGH

    return HandConfidence(
        level=level,
        mean_visibility=float("nan"),
        missing_landmark_count=missing,
        rigidity_error=rigidity,
        source="geometric_fallback",
    )


def frame_confidence(hands: List[HandConfidence]) -> Confidence:
    """Frame-level confidence = min over tracked hands.

    With zero hands tracked the frame is Confidence.NONE — downstream stages
    hold last state and re-anchor on reacquisition (DECISIONS D9).
    """
    if not hands:
        return Confidence.NONE
    return min(h.level for h in hands)
