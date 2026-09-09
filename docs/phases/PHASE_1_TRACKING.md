# Phase 1 — Hand Tracking (fully specified) — **STATUS: COMPLETE (2026-09-07)**

Goal: reliable 2-hand landmarks + the measurement infrastructure every later
phase depends on. **Nothing else.**

## Tasks

- [x] T1.1 Environment: create Python 3.10 env; `pip install mediapipe opencv-python numpy`; download `hand_landmarker.task` model into `models/`
- [x] T1.2 Camera probe: script enumerates camera capabilities, logs actual supported resolution/FPS modes; pick 1280×720@30 (or best ≥30)
- [x] T1.3 `vision/hand_tracker.py`: HandLandmarker VIDEO mode wrapper (2 hands), timestamped frames, drops late frames
- [x] T1.4 `vision/landmark_processor.py`: normalize to Y-up view space; compute hand-scale (bounding box diag) for scale-invariant thresholds
- [x] T1.5 `vision/confidence.py`: visibility aggregation → HIGH/MEDIUM/LOW/NONE
- [x] T1.6 `debug/visualizer.py`: draw landmarks, raw vs filtered toggle, FPS, confidence, handedness
- [x] T1.7 `debug/telemetry.py`: FPS + per-stage latency logging (CSV)
- [x] T1.8 Unit tests: coordinate conversion, confidence policy (19 tests passing)

## Exit criteria status (2026-09-07)

- **2 hands tracked simultaneously, handedness correct**: ✅ verified live; mediapipe 1.0.1 API verified against installed package (synchronous `detect_for_video`, direct `Image` construction).
- **Landmark visibility values recorded**: ⚠️ **blocked by mediapipe 1.0.1** — the Tasks hand landmarker reports `visibility = None` per landmark. Documented deviation **D9a**: geometric fallback (out-of-frame count + palm-basis rigidity + handedness score) drives the confidence policy; the visibility path re-activates automatically if a future build populates visibility.
- **Confidence buckets behave sensibly**: ✅ verified via unit tests + live fallback path.
- **Telemetry CSV written with per-frame latencies**: ✅ (`telemetry_phase1.csv`).
- **≥ 30 FPS sustained with debug overlay on**: ⚠️ **not yet verified** — only a short 39-frame smoke run exists (~9.5 FPS avg, warmup-dominated). Needs a proper sustained run (≥ 60 s) with hands in view; detect_ms ~60–160 ms in the smoke run suggests mediapipe CPU inference may be the bottleneck. **Carried into Phase 2 as a blocking measurement task.**

## Exit criteria

- ≥ 30 FPS sustained with debug overlay on
- 2 hands tracked simultaneously, handedness correct
- Landmark visibility values recorded; confidence buckets behave sensibly (cover camera → LOW, restore → HIGH)
- Telemetry CSV written with per-frame latencies

## Deliberately NOT in Phase 1

No filtering (raw only, but the Frame dataclass already carries the filtered
slot), no gestures, no Blender. Phase 2 adds filters to the existing Frame flow.

## Actuals / deviations recorded

- mediapipe 1.0.1 API differs from older docs: `detect_for_video` is synchronous; `Image(image_format, data)` constructor; result fields `hand_landmarks`/`handedness`/`hand_world_landmarks`. Documented in `vision/hand_tracker.py` docstring.
- D9a confidence fallback (see `docs/DECISIONS.md`) — visibility unavailable.
- No `vision/filters.py` / `vision/calibration.py` yet — Phase 2 / Phase 10 scope.

## Notes

- MediaPipe Tasks API (`mediapipe.tasks.python.vision.HandLandmarker`), not legacy solutions.
- Model file: `hand_landmarker.task` (Google AI Edge download; not pip-installed).
- If mediapipe 1.0.1 API differs from docs, verify signatures against installed package before coding against them.
