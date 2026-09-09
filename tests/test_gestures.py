"""Unit tests for the Phase 3 gesture system (T3.x).

Covers on synthetic landmark sequences:

- activation flicker never reaches ACTIVE (temporal confirmation)
- PINCH activation/release cycle with a hysteresis band
- hysteresis: an in-band reading activates nothing on a fresh machine
- OPEN_PALM / FIST detection from extended-finger counts
- LOW/NONE confidence HOLDS the machine silently (invariant 5)
- a frame with no hands releases any gesture in progress
- release flicker keeps the gesture ACTIVE (min_release_frames)
"""

import numpy as np

from config import settings
from gestures.definitions import extended_finger_count
from gestures.gesture_engine import GestureEngine, GestureState
from vision.frame import Confidence, Frame, HandFrame

# ------------------------------------------------------------- synthetic hands

FINGER_X = {
    "index": -0.05,
    "middle": 0.00,
    "ring": 0.05,
    "pinky": 0.08,
}


def make_hand(extended=("index", "middle", "ring", "pinky"),
              thumb_extended=True, pinch=None, handedness="Right",
              scale=0.5) -> HandFrame:
    """Synthetic hand in view space.

    - `extended`: main fingers that are straight (others curled to the palm)
    - `thumb_extended`: thumb straight or tucked
    - `pinch`: normalized thumb-tip→index-tip gap (× scale = view units);
      when set, thumb + index tips are placed on a horizontal line near the
      palm at that gap (so a closed pinch does not read as extended fingers)
    """
    lm = np.zeros((21, 3), dtype=np.float32)
    lm[0] = (0.0, 0.0, 0.0)                       # wrist
    lm[1] = (-0.05, 0.03, 0.0)                    # thumb CMC
    lm[2] = (-0.07, 0.09, 0.0)                    # thumb MCP
    lm[3] = (-0.09, 0.15, 0.0)                    # thumb IP
    lm[4] = ((-0.11, 0.20, 0.0) if thumb_extended
             else (-0.04, 0.06, 0.0))             # thumb tip
    for name, (mcp, pip, dip, tip) in {
        "index": (5, 6, 7, 8),
        "middle": (9, 10, 11, 12),
        "ring": (13, 14, 15, 16),
        "pinky": (17, 18, 19, 20),
    }.items():
        x = FINGER_X[name]
        lm[mcp] = (x, 0.12, 0.0)
        lm[pip] = (x, 0.22, 0.0)
        lm[dip] = (x, 0.30, 0.0)
        lm[tip] = (x, 0.38, 0.0) if name in extended else (x, 0.10, 0.0)
    if pinch is not None:
        # near-palm pinch pose: both tips curled toward each other, neither
        # reads as "extended" by the wrist-distance test
        gap = pinch * scale
        lm[4] = (-0.05, 0.15, 0.0)
        lm[8] = (-0.05 + gap, 0.15, 0.0)
    return HandFrame(
        landmarks=lm,
        visibility=np.full(21, np.nan, dtype=np.float32),
        hand_scale=scale,
        handedness=handedness,
        score=0.99,
    )


def pinch_hand(gap: float, **kw) -> HandFrame:
    """Pinch pose with a controlled normalized gap, other fingers neutral
    (2 extended — neither OPEN_PALM ≥ 4 nor FIST ≤ 1 fires on it alone).

    Note the pinch override curls the index tip toward the thumb, so the
    two extended fingers are middle + ring.
    """
    return make_hand(extended=("middle", "ring"), pinch=gap, **kw)


def frame_with(hands, confidence=Confidence.HIGH, ts=0) -> Frame:
    """Frame carrying `hands` as the FILTERED hands (invariant 2)."""
    return Frame(
        seq=ts, timestamp_ms=ts, hands=[],
        filtered_hands=hands, confidence=confidence,
    )


# --------------------------------------------------------------------- tests

def test_extended_finger_count():
    assert extended_finger_count(
        make_hand(extended=("index", "middle", "ring", "pinky"), pinch=None)
    ) == 5
    assert extended_finger_count(
        make_hand(extended=(), thumb_extended=False, pinch=None)
    ) == 0
    assert extended_finger_count(
        make_hand(extended=("index", "middle", "ring"),
                  thumb_extended=False, pinch=None)
    ) == 3


def test_activation_flicker_never_reaches_active():
    """Pinch readings shorter than min_confirm_frames never activate."""
    eng = GestureEngine()
    events = []
    ts = 0
    for _ in range(3):
        # 2 frames pinched (< GESTURE_CONFIRM_FRAMES_ON=3), then 3 open
        for _ in range(2):
            events += eng.update(frame_with([pinch_hand(0.10)], ts=ts)); ts += 1
        for _ in range(3):
            events += eng.update(frame_with([pinch_hand(0.70)], ts=ts)); ts += 1
    assert not any(e.event == "activated" for e in events)
    assert eng.states["PINCH"] is GestureState.IDLE


def test_pinch_activates_and_releases_with_hysteresis():
    eng = GestureEngine()
    ts = 0
    # closed 3 frames → activated on the 3rd
    activated_at = None
    for i in range(3):
        evs = eng.update(frame_with([pinch_hand(0.10)], ts=ts)); ts += 1
        for e in evs:
            if e.event == "activated":
                activated_at = i
                assert e.gesture == "PINCH"
    assert activated_at == 2
    assert eng.states["PINCH"] is GestureState.ACTIVE

    # in-band gap (0.35 < 0.45 < 0.55): stays ACTIVE, keeps updating
    evs = eng.update(frame_with([pinch_hand(0.45)], ts=ts)); ts += 1
    assert any(e.event == "updated" for e in evs)
    assert eng.states["PINCH"] is GestureState.ACTIVE

    # open for min_release_frames → released
    released = False
    for _ in range(settings.GESTURE_CONFIRM_FRAMES_OFF):
        evs = eng.update(frame_with([pinch_hand(0.70)], ts=ts)); ts += 1
        released = released or any(e.event == "released" for e in evs)
    assert released
    assert eng.states["PINCH"] is GestureState.IDLE


def test_hysteresis_band_does_not_activate_fresh():
    """A fresh machine never activates inside the hysteresis band."""
    eng = GestureEngine()
    evs = eng.update(frame_with([make_hand(pinch=0.45)], ts=0))
    assert not any(e.event == "activated" for e in evs)
    assert eng.states["PINCH"] is GestureState.IDLE


def test_release_flicker_keeps_gesture_active():
    eng = GestureEngine()
    ts = 0
    for _ in range(3):
        eng.update(frame_with([pinch_hand(0.10)], ts=ts)); ts += 1
    assert eng.states["PINCH"] is GestureState.ACTIVE
    # 2 open frames (< min_release_frames): must NOT release yet
    flick_evs = []
    for _ in range(2):
        flick_evs += eng.update(frame_with([pinch_hand(0.70)], ts=ts)); ts += 1
    assert eng.states["PINCH"] is GestureState.RELEASING
    assert not any(e.event == "released" for e in flick_evs)
    # closing again before the release window: back to ACTIVE (the flip
    # frame re-arms; the next frame resumes updates)
    evs = eng.update(frame_with([pinch_hand(0.10)], ts=ts)); ts += 1
    assert eng.states["PINCH"] is GestureState.ACTIVE
    assert not any(e.event == "released" for e in evs)
    evs = eng.update(frame_with([pinch_hand(0.10)], ts=ts)); ts += 1
    assert any(e.event == "updated" for e in evs)


def test_open_palm_and_fist_detection():
    eng = GestureEngine()
    ts = 0
    # hold an open palm → OPEN_PALM activates, FIST does not
    palm = make_hand(extended=("index", "middle", "ring", "pinky"), pinch=None)
    for _ in range(3):
        eng.update(frame_with([palm], ts=ts)); ts += 1
    assert eng.states["OPEN_PALM"] is GestureState.ACTIVE
    assert eng.states["FIST"] is GestureState.IDLE

    # hold a fist → FIST activates; OPEN_PALM releases after its window
    fist = make_hand(extended=(), thumb_extended=False, pinch=None)
    for _ in range(settings.GESTURE_CONFIRM_FRAMES_OFF + 1):
        eng.update(frame_with([fist], ts=ts)); ts += 1
    assert eng.states["FIST"] is GestureState.ACTIVE
    assert eng.states["OPEN_PALM"] is GestureState.IDLE


def test_low_confidence_holds_silently():
    eng = GestureEngine()
    ts = 0
    for _ in range(3):
        eng.update(frame_with([pinch_hand(0.10)], ts=ts)); ts += 1
    assert eng.states["PINCH"] is GestureState.ACTIVE
    # LOW confidence while still pinching → silent HOLD, no events, no state
    # change (invariant 5)
    evs = eng.update(
        frame_with([pinch_hand(0.10)], confidence=Confidence.LOW, ts=ts)
    ); ts += 1
    assert evs == []
    assert eng.states["PINCH"] is GestureState.ACTIVE
    # confidence restored → updates resume
    evs = eng.update(frame_with([pinch_hand(0.10)], ts=ts)); ts += 1
    assert any(e.event == "updated" for e in evs)


def test_hand_leaving_frame_releases_gesture():
    eng = GestureEngine()
    ts = 0
    for _ in range(3):
        eng.update(frame_with([pinch_hand(0.10)], ts=ts)); ts += 1
    assert eng.states["PINCH"] is GestureState.ACTIVE
    # no hands at all → gesture releases immediately
    evs = eng.update(frame_with([], ts=ts)); ts += 1
    assert any(e.event == "released" and e.gesture == "PINCH" for e in evs)
    assert eng.states["PINCH"] is GestureState.IDLE