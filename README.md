# GestureForge — Tony Stark–Style Hand Gesture Control for Blender

Real-time hand-gesture control of 3D objects in Blender, engineered for
**stable + responsive + intentional** interaction — not a jittery gesture demo.

## Locked Architecture (summary)

- **Vision**: MediaPipe Tasks `HandLandmarker` (VIDEO mode, 2 hands)
- **App Python**: 3.10 (miniconda) — vision process, independent of Blender
- **Blender**: 4.5.9 (portable, bundled Python 3.11) — add-on receives commands
- **IPC**: UDP localhost, JSON messages (move to WebSocket only if needed)
- **Filtering**: One Euro Filter + adaptive dead zone + MAD outlier rejection
- **Interaction**: relative deltas from per-gesture anchors, arcball-style rotation
- **Gestures**: declarative `Gesture` definitions + hysteresis state machine

Full rationale: `docs/DECISIONS.md`

## Layout

```
/vision        hand tracking, filtering, confidence, calibration
/gestures      gesture engine, state machine, definitions
/interaction   rotation / scale / translation / selection controllers
/communication UDP protocol, sender (vision side), receiver (Blender side)
/blender       add-on, object controller, scene manager
/config        settings
/debug         visualizer, telemetry
/docs          decisions, specs, architecture, phase plans
/tests         unit tests
```

## Phase Plan

See `docs/phases/` — Phase 1 (tracking) is fully specified; later phases are
stubs that get expanded when the previous phase passes its exit criteria.

## Status (2026-09-09)

| Phase | Status |
|---|---|
| 1 — Tracking | ✅ complete (D9a confidence fallback) |
| 2 — Filtering | ✅ complete — T2.1–T2.9 (T2.9 resolved as a documented ~22 FPS deviation, D10; filter tuned live: MAD gate + dead-zone fixes for fast-wave/fist tracking) |
| 3 — Gestures | 🔄 in progress — T3.1–T3.4 done (PINCH/OPEN_PALM/FIST + hysteresis engine, 47 tests); T3.6 live validation pending |
| 4–10 | ⬜ not started |

Deviations: D9a (mediapipe 1.0.1 provides no landmark visibility scores; a
documented geometric fallback drives the confidence policy) and D10 (≥ 30 FPS
accepted at ~22 FPS headless on this machine) — `docs/DECISIONS.md`.

## Quickstart (Phase 1, once implemented)

```bash
# vision side (Python 3.10 env)
pip install -r requirements.txt
python -m vision.main
```
