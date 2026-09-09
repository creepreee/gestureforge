# Locked Architectural Decisions

Status: **FINAL** — changes require a new dated entry explaining what changed and why.

Date locked: 2026-09-07

---

## D10 — Performance: ≥ 30 FPS criterion accepted as a deviation at ~22 FPS (2026-09-09)

**What changed:** T2.9 measured the binding constraint on this machine
(mediapipe 1.0.1 CPU/XNNPACK, Windows laptop): hand-in-frame inference is
~45 ms/frame (p50 44.5 ms) → hard ceiling ≈ 22 FPS headless. Levers ruled out
by measurement: GPU delegate not compiled into this build (`GPU processing is
disabled in build flags`); input resolution is irrelevant (model resizes
internally — 720p 47 ms vs 640p 56 ms); threaded capture and batched
telemetry already landed. The spec's ≥ 30 FPS criterion (spec §16) is accepted
as a **documented deviation at ~22 FPS headless** for Phase 2.

Rationale: the ≥ 30 FPS target came from the JITTER_DESIGN noise model's
~20-frame σ window assumption; at ~22 FPS the σ window is ~14 frames, which
keeps the dead zone and outlier gate functional (validated in unit tests +
live runs). The debug overlay (which drops FPS to ~13–15 at 720p) is
development-only; production vision → Blender is headless + UDP (D4), so
~22 FPS is the actual operating point. Revisit in Phase 10 with a
GPU-capable mediapipe build.

---

## D9a — Confidence fallback: geometric rigidity (deviation from D9, 2026-09-07)

**What changed:** mediapipe 1.0.1's `HandLandmarker` does **not** populate
`visibility` (each landmark reports `None` — verified empirically on
2026-09-07). The primary D9 signal is therefore unavailable, and D9's policy
structure (HIGH/MEDIUM/LOW/NONE → control/filtering/HOLD) is kept, but driven
by a documented geometric fallback:

- landmarks outside the [0,1] image frame → counted as missing
- palm-basis rigidity: wrist→index-MCP vs wrist→middle-MCP length ratio is
  quasi-rigid for a real hand; strong deviation ⇒ degraded tracking
- handedness classification score as a weak quality proxy

The primary visibility path re-activates automatically if a future mediapipe
build reports visibility again (NaN detection at runtime, see
`vision/confidence.py`). Reference rigidity ratio measured 2026-09-07:
0.76 (config: `RIGIDITY_REFERENCE_RATIO`), to be re-calibrated in Phase 10.

---

## D1 — Hand tracking: MediaPipe Tasks `HandLandmarker`

**Chosen:** MediaPipe Tasks API `HandLandmarker`, `running_mode=VIDEO`, `num_hands=2`, model `hand_landmarker.task`.

| Option | Verdict | Why |
|---|---|---|
| MediaPipe Tasks HandLandmarker | ✅ chosen | 21 3D landmarks/hand, per-landmark visibility scores, 30+ FPS CPU on Windows, no GPU setup, Apache 2.0 |
| OpenCV Haar/DNN hands | ❌ | No per-landmark 3D output, weaker confidence signal |
| Leap Motion / depth cams | ❌ | Extra hardware; project requires webcam |
| Custom trained model | ❌ | Months of work, no benefit at this scale |

The Tasks API (not legacy `mp.solutions.hands`) is chosen because legacy solutions are deprecated; Tasks gives structured `HandLandmarkerResult` with handedness + landmark visibility.

## D2 — Vision Python: 3.10 (miniconda), separate from Blender

**Chosen:** system miniconda Python **3.10.19** for the vision process.

Reason: mediapipe 1.0.1 (PyPI, Aug 2026) ships wheels for Python 3.9–3.12 only. Blender 4.5 bundles Python 3.11, but installing mediapipe/opencv into Blender's bundled Python is fragile and couples the two processes. Vision and Blender stay **separate processes** (D4).

## D3 — Blender: 4.5.9 portable

**Chosen:** `C:/users/ubaid_i2c/Downloads/blender-4.5.9-windows-x64/blender-4.5.9-windows-x64/blender.exe` (verified on disk; bundled Python 3.11 — `python311.dll` present, `4.5/python` dir).

The add-on targets the Blender 4.5 API. No bundled-Python package installs required for Phase 1–9: the add-on only needs stdlib (`socket`, `json`).

## D4 — IPC: UDP localhost, JSON lines

**Chosen:** UDP datagrams, 127.0.0.1, JSON payload, vision → Blender (commands) and optional Blender → vision (ack/object state later).

| Option | Verdict | Why |
|---|---|---|
| UDP | ✅ chosen | Newest datagram wins — stale packets are dropped naturally; lowest latency; no connection state |
| TCP | ❌ | Head-of-line blocking adds jitter to control stream |
| WebSocket | ❌ (for now) | Extra dep in Blender; revisit only if bidirectional streaming gets complex |
| OSC | ❌ | Nice but non-standard typing; JSON is debuggable |

Rules: send at camera frame rate, include monotonically increasing `seq` + `t_send`, receiver discards out-of-order packets. Message schema lives in `communication/protocol.py` (single source of truth).

## D5 — Filtering stack: One Euro Filter + adaptive dead zone + MAD outlier rejection

**Chosen combination** (and why each is in/out):

- **One Euro Filter** (per landmark coordinate) — velocity-adaptive low-pass: smooth when slow (kills jitter), responsive when fast (no lag). This is the core answer to "don't hide jitter behind heavy smoothing."
- **Adaptive dead zone** — dead-zone radius derived from measured noise σ (see `docs/JITTER_DESIGN.md`), not a magic constant.
- **MAD outlier rejection** — median absolute deviation gate per landmark; a sudden 0.94 spike is rejected, not clamped.
- ❌ Plain EMA — fixed lag/responsiveness tradeoff, can't do both.
- ❌ Kalman per landmark — overkill; constant-velocity assumptions fit hand motion poorly and add tuning burden.
- ❌ Hysteresis on coordinates — hysteresis belongs to the *gesture state machine* (D7), not the filter.

## D6 — Interaction model: relative deltas from anchors + arcball rotation

- On gesture activation: record anchor (hand position, object state). Deltas drive transforms. No absolute mapping.
- Rotation uses **hybrid: screen-space arcball** — hand displacement maps to rotation about a camera-aligned axis via virtual trackball math; hand roll (orientation) adds a secondary axis. Rationale: pure displacement feels 2D, pure hand-orientation is unstable around the palm normal; the hybrid gives the "holographic" feel.

## D7 — Gesture system: declarative definitions + hysteresis state machine

```python
Gesture(name, activation_condition, update_condition, release_condition,
        min_confirm_frames, min_release_frames)
```

State machine per gesture: `IDLE → PENDING → ACTIVE → RELEASING → IDLE`, with enter/exit thresholds (hysteresis) and temporal confirmation (N frames). Prevents PINCH/NO_PINCH flicker near thresholds.

## D8 — Camera-motion compensation: deferred

Phase 1–8 assume a static camera. Raw image-space coordinates are used with normalization by hand bounding-box scale (makes thresholds distance-invariant). If camera motion proves to be a real noise source during testing, revisit with optical-flow background compensation — **not** assumed up front.

## D9 — Confidence handling

Landmark `visibility` → per-frame confidence. HIGH → normal control; MEDIUM → stronger filtering (raise One Euro `min_cutoff` adaptation); LOW → freeze object state, keep last stable pose; NO HAND → hold last state, re-anchor on reacquisition (prevents jumps).
