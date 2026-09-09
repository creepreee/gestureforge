# Architecture

Status: FINAL per `DECISIONS.md`. Data flows top→down; layers never skip.

```
Camera (OpenCV, 1280x720@30)
   ↓
Hand Tracker (MediaPipe HandLandmarker, VIDEO mode, 2 hands)
   ↓
Landmark Processor (normalize → Y-up view space, scale by hand bbox)
   ↓
Filtering (One Euro per landmark + MAD outlier rejection)   ← raw kept alongside
   ↓
Confidence (visibility → HIGH/MEDIUM/LOW/NONE policy)
   ↓
Gesture Recognition (declarative Gesture conditions)
   ↓
Gesture State Machine (IDLE→PENDING→ACTIVE→RELEASING, hysteresis + N-frame confirm)
   ↓
Interaction Manager (mode: ROTATE/SCALE/TRANSLATE/SELECT; per-gesture anchors)
   ↓
Controllers (rotation=arcball hybrid, scale=distance ratio, translation=delta)
   ↓
Communication (UDP JSON, seq+timestamp, newest-wins)
   ↓
Blender Add-on (modal timer receiver → object_controller applies transforms)
```

## Module map (1 file = 1 responsibility)

```
/vision
    hand_tracker.py         MediaPipe wrapper, frame loop entry
    landmark_processor.py   normalization, Y-up conversion, hand-scale
    confidence.py           visibility → confidence level policy
    filters.py              OneEuroFilter, MAD outlier gate (pure, unit-tested)
    calibration.py          noise σ estimation, range capture, threshold config
/gestures
    gesture_engine.py       evaluates Gesture definitions each frame
    state_machine.py        hysteresis + temporal confirmation
    definitions.py          PINCH, OPEN_PALM, FIST, TWO_HAND_SCALE, ...
/interaction
    interaction_manager.py  mode arbitration, anchor lifecycle
    rotation_controller.py  arcball hybrid math
    scale_controller.py     D/D0 ratio → clamped scale
    translation_controller.py
    selection_controller.py
/communication
    protocol.py             message schema (single source of truth)
    sender.py               vision side
    receiver.py             reference receiver (tests)
/blender_addon
    __init__.py             Blender add-on entry, modal timer operator
    object_controller.py    applies transforms to target object
    scene_manager.py        target selection, properties
/config
    settings.py             all tunables, no magic numbers anywhere else
/debug
    visualizer.py           OpenCV overlay: raw vs filtered, state, anchors
    telemetry.py            FPS, latency, filter stats
/main.py                    vision process entry point
```

## Key invariants

1. **Raw vs filtered are both carried through** every stage (`Frame` dataclass holds both) — debug and tuning depend on it.
2. **No layer skips**: gesture engine only sees filtered + confidence; Blender only sees interaction intents.
3. **Anchors freeze on release**: object state persists; next activation re-anchors (no jumps).
4. **Blender add-on is dumb**: it applies pose commands; all math lives in the vision process (keeps Blender at ≤1 ms/frame and makes the backend swappable).
5. **Failure mode**: any stage can emit `HOLD` (keep last stable state) instead of a value — confidence policy drives this.

## Process model

Two OS processes: vision (Python 3.10) and Blender (Python 3.11), coupled only by UDP. Either can restart independently. This is what makes the 3D engine swappable (spec §13).
