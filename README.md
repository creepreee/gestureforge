# GestureForge

**Tony Stark–style hand-gesture control for Blender — built for stable, responsive, intentional
interaction, not a jittery demo.**

Hold up your hand, make a fist, and the object in your viewport rotates with it. GestureForge
runs MediaPipe hand tracking in its own Python process, filters the noise out, and streams
clean deltas to a small Blender add-on over localhost UDP.

```
webcam ──► MediaPipe HandLandmarker ──► One Euro + dead-zone + MAD filters ──► gesture engine
                                                                                    │
                                                                      UDP :9870 (JSON)
                                                                                    ▼
                                                        Blender add-on (stdlib only) ──► object
```

- **Vision side:** Python 3.10, MediaPipe Tasks `HandLandmarker` (VIDEO mode, 2 hands)
- **Blender side:** 4.5.x, a stdlib-only add-on that just applies deltas it receives
- **IPC:** UDP localhost, JSON — no sockets library beyond `socket`, no shared dependencies
- **Filtering:** One Euro filter + adaptive dead zone + MAD outlier rejection
- **Interaction:** relative deltas from a per-gesture anchor, arcball-style rotation

---

## Features

- **No jitter.** A four-stage filter chain (One Euro → adaptive dead zone → MAD outlier gate →
  confidence-scaled smoothing) tuned live, not in theory.
- **No jumps.** Rotation is applied as *relative deltas* from an anchor captured when the
  gesture starts. Release = frozen. Re-grab = new anchor.
- **No accidental gestures.** Hysteresis state machine: a gesture must hold for N frames to
  activate and drop for M frames to release. Fist no longer reads as pinch.
- **Two hands supported** by the tracker; the primary (highest-confidence) hand drives
  interaction.
- **Runs headless.** `--no-window` for a machine with no display; `--no-udp` to test tracking
  without Blender.
- **Testable.** 6 pytest modules cover filters, gestures, confidence, rotation and the wire
  protocol.

---

## Requirements

| Piece | Version |
|---|---|
| Python (vision process) | **3.10** — *not* Blender's bundled Python |
| Blender | 4.5.x |
| Webcam | any, 720p30 or better |
| OS | Windows / Linux / macOS (developed on Windows 10) |

---

## Install

### 1. Vision side

```bash
git clone https://github.com/creepreee/gestureforge
cd gestureforge

python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # Linux / macOS

pip install -r requirements.txt
```

`requirements.txt`: `mediapipe>=1.0.1`, `opencv-python>=4.10`, `numpy>=2.0`.

### 2. Get the hand model

The MediaPipe model file is **not** in the repo (it's 7.5 MB of binary). Download it once:

```bash
mkdir models
curl -L -o models/hand_landmarker.task \
  https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task
```

Or grab it from the [MediaPipe hand landmarker docs](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker).
The path is read from `config/settings.py → MODEL_PATH`.

### 3. Blender side

Either:

- **Preferences → Add-ons → Install…** and pick `gestureforge_bridge.zip` (prebuilt, in the
  repo root), **or**
- zip the `blender_addon/` folder yourself and install that.

Then enable **GestureForge Bridge** in the add-on list.

---

## Quickstart

```bash
# 1. start the vision process (leave it running)
python -m vision.main
```

In Blender:

1. `3D View → N → GestureForge`
2. Pick the **target object**
3. Press **Start Listening**
4. Make a **FIST** and move/tilt your hand — the object rotates relative to where you grabbed it.

Release the fist and the object freezes. Re-grab and it anchors again from that new pose — no
snap-back, no accumulated drift.

Useful flags for the vision process:

| Flag | Effect |
|---|---|
| `--no-window` | headless (no OpenCV preview window) |
| `--no-udp` | tracking only, nothing sent to Blender |
| `--no-telemetry` | disable the telemetry log |
| `--camera N` | pick a different camera index |
| `--duration S` | auto-exit after S seconds |
| `--record-landmarks FILE` | dump landmark streams for offline analysis |

---

## Gestures

| Gesture | How | Drives |
|---|---|---|
| **PINCH** | thumb tip to index tip, distance below `PINCH_DISTANCE_ON` | scale / grab |
| **OPEN_PALM** | 4+ fingers extended | release / neutral |
| **FIST** | 1 or fewer fingers extended | rotate (trackball) |

All thresholds are **normalised by hand scale**, so they behave the same whether your hand is
near the camera or far from it.

---

## Tuning

Everything lives in `config/settings.py`. The knobs that matter:

| Setting | Default | What it changes |
|---|---|---|
| `ONE_EURO_MIN_CUTOFF_HZ` | 3.0 | Lower = steadier when still |
| `ONE_EURO_BETA` | 8.0 | Higher = snappier when moving fast |
| `DEAD_ZONE_K_SIGMA` | 2.5 | Dead-zone radius as a multiple of measured noise |
| `OUTLIER_N_MAD` | 4.0 | Outlier rejection strictness |
| `PINCH_DISTANCE_ON` / `_OFF` | 0.22 / 0.38 | Pinch hysteresis (enter / exit) |
| `ROTATION_SENSITIVITY` | 3.0 | Degrees of rotation per unit of hand travel |
| `UDP_SEND_PORT` / `UDP_RECEIVE_PORT` | 9870 / 9871 | Wire ports (keep both sides in sync) |

Filters adapt to measured per-frame noise at runtime, so a noisy webcam raises its own dead
zone instead of needing a hand-tuned constant.

---

## Debug tools

```bash
python debug/visualizer.py        # live landmark overlay
python debug/telemetry.py         # log confidence / noise / FPS
python debug/calibrate_gestures.py  # print live gesture thresholds
python debug/diagnose_detection.py  # why is the hand not detected?
python debug/probe_camera.py      # list working camera indices
```

`docs/JITTER_DESIGN.md` explains the filter chain; `docs/DECISIONS.md` records every design
choice with the measurement that justified it.

---

## Tests

```bash
pytest
```

Covers the wire protocol, confidence policy, filters, gesture state machine, landmark
processing and rotation math. No camera or Blender required.

---

## Project status

| Phase | Status |
|---|---|
| 1 — Tracking | ✅ complete |
| 2 — Filtering | ✅ complete |
| 3 — Gestures (PINCH / OPEN_PALM / FIST + hysteresis) | ✅ complete |
| 4 — Rotation (arcball hybrid + UDP streaming) | 🔄 live Blender validation pending |
| 5–8 — Scale, translate, select, multi-hand | ⬜ not started |
| 9 — Blender add-on | 🔄 early delivery done (modal UDP receiver + object controller) |
| 10 — Polish | ⬜ not started |

Known deviations are documented in `docs/DECISIONS.md` (D9a, D10) rather than hidden — for
example MediaPipe 1.0.1 provides no landmark visibility scores, so confidence is derived from a
documented geometric fallback, and ~22 FPS headless is accepted as the floor on the dev machine.

---

## Troubleshooting

| Symptom | Fix |
|---|---|
| `model_asset_path` error at startup | `models/hand_landmarker.task` is missing — see step 2 |
| Hand never detected | `python debug/probe_camera.py`, then `--camera N`; check lighting |
| Object spins continuously | Old build — rotation is emitted as per-frame increments now. Pull latest |
| Object moves but Blender ignores it | The add-on must be listening on the same port the vision process sends to (default `9870` both sides) |
| Tracking is laggy | Lower `CAMERA_FPS` to 30, close other camera apps, or raise `ONE_EURO_BETA` slightly |
| Fist registers as pinch | Raise `PINCH_DISTANCE_ON` slightly, or re-run `debug/calibrate_gestures.py` |

---

## Repo layout

```
vision/          hand tracking, filtering, confidence, calibration
gestures/        gesture engine, state machine, declarative definitions
interaction/     rotation / scale / translation controllers
communication/   UDP protocol, sender (vision), receiver (Blender)
blender_addon/   the add-on: modal UDP receiver + object controller
config/          settings (all tunables)
debug/           visualizer, telemetry, calibration, camera probes
docs/            architecture, decisions, jitter design, phase plans
tests/           pytest suite
```

---

## License

MIT — see [LICENSE](LICENSE).
