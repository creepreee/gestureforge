"""Shared Phase 1 data structures (single source of truth for the pipeline).

Per ARCHITECTURE invariant 1: raw and filtered landmarks are carried through
every stage side by side. Phase 1 fills only `raw`; Phase 2 fills `filtered`
into the same slots (see docs/phases/PHASE_1_TRACKING.md, "Deliberately NOT
in Phase 1").
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum
from typing import Optional

import numpy as np


class Confidence(IntEnum):
    """Aggregated per-frame tracking confidence (DECISIONS D9).

    Ordered so `min()` over hands yields the frame-level (worst) confidence.
    """

    NONE = 0
    LOW = 1
    MEDIUM = 2
    HIGH = 3


# MediaPipe hand landmark indices (21 landmarks, fixed order).
class Landmark:
    WRIST = 0
    THUMB_CMC = 1
    THUMB_MCP = 2
    THUMB_IP = 3
    THUMB_TIP = 4
    INDEX_MCP = 5
    INDEX_PIP = 6
    INDEX_DIP = 7
    INDEX_TIP = 8
    MIDDLE_MCP = 9
    MIDDLE_PIP = 10
    MIDDLE_DIP = 11
    MIDDLE_TIP = 12
    RING_MCP = 13
    RING_PIP = 14
    RING_DIP = 15
    RING_TIP = 16
    PINKY_MCP = 17
    PINKY_PIP = 18
    PINKY_DIP = 19
    PINKY_TIP = 20

    COUNT = 21


@dataclass
class HandFrame:
    """One tracked hand in normalized Y-up view space.

    `landmarks`   (21, 3) float32: raw MediaPipe coords converted to view space
                  (x right, y up, centered on frame, range roughly [-1, 1]).
    `visibility`  (21,) float32: per-landmark visibility scores as reported.
    `hand_scale`  length of the hand bounding-box diagonal in view space —
                  the scale-invariant unit all thresholds are divided by.
    `handedness`  "Left" / "Right" as reported for the *image* (MediaPipe
                  assumes mirrored input by default; see hand_tracker).
    `score`       handedness classification score [0, 1].
    """

    landmarks: np.ndarray            # (21, 3)
    visibility: np.ndarray           # (21,)
    hand_scale: float
    handedness: str
    score: float


@dataclass
class Frame:
    """Everything the pipeline produces for one camera frame."""

    seq: int                         # monotonic frame counter
    timestamp_ms: int                # capture timestamp (monotonic, ms)
    hands: list = field(default_factory=list)   # list[HandFrame]
    confidence: Confidence = Confidence.NONE
    # Filled by the Phase 2 filter stack (vision/filters.py): filtered
    # counterparts of `hands`, same order, same fields.
    filtered_hands: Optional[list] = None
