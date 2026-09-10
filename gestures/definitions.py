"""Declarative gesture definitions (Phase 3, DECISIONS D7).

Each gesture is a pure-condition `Gesture` evaluated by the hysteresis
state machine in `gesture_engine.py`:

    Gesture(name, activation, update, release,
            min_confirm_frames, min_release_frames)

- `activation(ctx)` — enter PENDING (hysteresis ON threshold)
- `update(ctx)`     — called every ACTIVE frame; returns a payload the
                      interaction layer consumes (Phase 4 anchors/deltas)
- `release(ctx)`    — leave ACTIVE (hysteresis OFF threshold)

Conditions see only FILTERED hands + confidence (ARCHITECTURE invariant 2).
Distances are normalized by `hand_scale` so thresholds are distance-invariant
(JITTER_DESIGN §8). The σ-adaptive refinement (μ + k·σ per §6) lands in the
Phase 10 calibration flow; defaults live in `config/settings.py`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, List, Optional, Tuple

import numpy as np

from config import settings
from vision.frame import Confidence, HandFrame, Landmark


@dataclass
class GestureContext:
    """Everything a gesture condition may read for one frame.

    `hands`/`hand_levels` are the FILTERED hands and their per-hand
    confidence levels, same order (ARCHITECTURE invariant 1 & 2).
    """

    hands: List[HandFrame]
    hand_levels: List[Confidence]
    frame_confidence: Confidence
    timestamp_ms: int

    def primary_hand(self) -> Optional[Tuple[HandFrame, Confidence]]:
        """The best-confidence tracked hand (ties → first), or None."""
        best: Optional[Tuple[HandFrame, Confidence]] = None
        for hand, level in zip(self.hands, self.hand_levels):
            if best is None or level > best[1]:
                best = (hand, level)
        return best


@dataclass
class Gesture:
    """Declarative gesture: pure conditions + hysteresis timing (D7)."""

    name: str
    activation: Callable[[GestureContext], bool]
    update: Callable[[GestureContext], Any]
    release: Callable[[GestureContext], bool]
    min_confirm_frames: int = settings.GESTURE_CONFIRM_FRAMES_ON
    min_release_frames: int = settings.GESTURE_CONFIRM_FRAMES_OFF


# ------------------------------------------------------------------ helpers

def _dist(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b))


def pinch_distance(hand: HandFrame) -> float:
    """Normalized thumb-tip→index-tip distance (÷ hand_scale, view units)."""
    d = _dist(hand.landmarks[Landmark.THUMB_TIP],
              hand.landmarks[Landmark.INDEX_TIP])
    return d / max(hand.hand_scale, 1e-6)


def _finger_extended(hand: HandFrame, tip: int, pip: int) -> bool:
    """Straight finger: tip farther from the wrist than the PIP joint.

    Straight fingers measure ~1.3-1.6× the PIP distance; curled ~0.7-0.9×,
    so a ratio of 1.0 separates them (threshold hysteresis + temporal
    confirmation handle the boundary band).
    """
    wrist = hand.landmarks[Landmark.WRIST]
    return _dist(hand.landmarks[tip], wrist) > (
        settings.FINGER_EXTENDED_RATIO * _dist(hand.landmarks[pip], wrist)
    )


def extended_finger_count(hand: HandFrame) -> int:
    """How many of the 5 fingers are extended (thumb uses its IP joint)."""
    fingers = [
        (Landmark.INDEX_TIP, Landmark.INDEX_PIP),
        (Landmark.MIDDLE_TIP, Landmark.MIDDLE_PIP),
        (Landmark.RING_TIP, Landmark.RING_PIP),
        (Landmark.PINKY_TIP, Landmark.PINKY_PIP),
        (Landmark.THUMB_TIP, Landmark.THUMB_IP),
    ]
    return sum(1 for tip, pip in fingers if _finger_extended(hand, tip, pip))


def _trio_extended(hand: HandFrame) -> bool:
    """True if ≥ 1 of middle/ring/pinky is extended.

    A PINCH keeps the other three fingers up (measured 2026-09-09: 100%
    extended during deliberate pinches); a FIST folds all of them (0%).
    This is what keeps a fist from "pinching" — the thumb always sits on
    the index in a fist (fist pinch-dist p50 0.102 vs pinch 0.067).
    """
    for tip, pip in (
        (Landmark.MIDDLE_TIP, Landmark.MIDDLE_PIP),
        (Landmark.RING_TIP, Landmark.RING_PIP),
        (Landmark.PINKY_TIP, Landmark.PINKY_PIP),
    ):
        if _finger_extended(hand, tip, pip):
            return True
    return False


# ------------------------------------------------------------ PINCH

def _pinch_activation(ctx: GestureContext) -> bool:
    hand_conf = ctx.primary_hand()
    if hand_conf is None:
        return False
    hand = hand_conf[0]
    return (
        pinch_distance(hand) < settings.PINCH_DISTANCE_ON
        and _trio_extended(hand)   # a fist always "pinches" — exclude it
    )


def _pinch_release(ctx: GestureContext) -> bool:
    hand_conf = ctx.primary_hand()
    if hand_conf is None:
        return True  # hand gone → pinch ends
    hand = hand_conf[0]
    return (
        pinch_distance(hand) > settings.PINCH_DISTANCE_OFF
        or not _trio_extended(hand)   # trio folds (fist closing) → end pinch
    )


def _pinch_update(ctx: GestureContext) -> float:
    hand_conf = ctx.primary_hand()
    if hand_conf is None:
        return float("nan")
    return pinch_distance(hand_conf[0])


# --------------------------------------------------------- OPEN_PALM

def _open_palm_activation(ctx: GestureContext) -> bool:
    hand_conf = ctx.primary_hand()
    if hand_conf is None:
        return False
    hand = hand_conf[0]
    # A pinch keeps 3-4 fingers extended — only the small thumb-index gap
    # separates it from an open palm (measured: pinch 0.067 vs palm 0.411).
    return (
        extended_finger_count(hand) >= settings.OPEN_PALM_ACTIVATE_EXTENDED
        and pinch_distance(hand) > settings.PINCH_DISTANCE_OFF
    )


def _open_palm_release(ctx: GestureContext) -> bool:
    hand_conf = ctx.primary_hand()
    if hand_conf is None:
        return True
    hand = hand_conf[0]
    return (
        extended_finger_count(hand) < settings.OPEN_PALM_RELEASE_EXTENDED
        or pinch_distance(hand) <= settings.PINCH_DISTANCE_ON
    )


def _open_palm_update(ctx: GestureContext) -> int:
    hand_conf = ctx.primary_hand()
    if hand_conf is None:
        return -1
    return extended_finger_count(hand_conf[0])


# ----------------------------------------------------------------- FIST

def _fist_activation(ctx: GestureContext) -> bool:
    hand_conf = ctx.primary_hand()
    if hand_conf is None:
        return False
    return extended_finger_count(hand_conf[0]) <= settings.FIST_ACTIVATE_EXTENDED


def _fist_release(ctx: GestureContext) -> bool:
    hand_conf = ctx.primary_hand()
    if hand_conf is None:
        return True
    return extended_finger_count(hand_conf[0]) > settings.FIST_RELEASE_EXTENDED


def _fist_update(ctx: GestureContext) -> int:
    hand_conf = ctx.primary_hand()
    if hand_conf is None:
        return -1
    return extended_finger_count(hand_conf[0])


# ------------------------------------------------------------- registry

def create_default_gestures() -> List[Gesture]:
    """The Phase 3 gesture set: PINCH, OPEN_PALM, FIST."""
    return [
        Gesture(
            name="PINCH",
            activation=_pinch_activation,
            update=_pinch_update,
            release=_pinch_release,
        ),
        Gesture(
            name="OPEN_PALM",
            activation=_open_palm_activation,
            update=_open_palm_update,
            release=_open_palm_release,
        ),
        Gesture(
            name="FIST",
            activation=_fist_activation,
            update=_fist_update,
            release=_fist_release,
        ),
    ]