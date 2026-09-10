# Phase 2 — Filtering (expanded 2026-09-07, implementation start)

Implement `vision/filters.py` per `docs/JITTER_DESIGN.md` §1–§5. All constants
live in `config/settings.py`; nothing hard-coded at call sites.

## Tasks

- [x] T2.1 `vision/filters.py` — `OneEuroFilter` (scalar): τ̂, derivative filter, speed-dependent cutoff, confidence-coupled effective cutoff (MEDIUM lowers cutoff; LOW freezes output = HOLD)
- [x] T2.2 `vision/filters.py` — online σ estimation: exponential moving variance `var_t = (1-α)var_{t-1} + α(x_t - x̄_t)²`, σ_t = √var_t (JITTER_DESIGN §1)
- [x] T2.3 `vision/filters.py` — adaptive dead zone, hysteresis-style (§2): inside radius r_dead = k·σ the output follows the input with a very low cutoff so slow real drift stays trackable; never hard-clips
- [x] T2.4 `vision/filters.py` — MAD outlier gate (§4): rolling median + MAD over w frames; reject > n·1.4826·MAD → substitute prediction; k_burst consecutive rejects → reset filter to raw value
- [x] T2.5 `vision/filters.py` — `HandFilter`: per-landmark per-coordinate chains (21×3), fills `Frame.filtered_hands` so raw + filtered ride together (ARCHITECTURE invariant 1)
- [x] T2.6 Wire into `vision/main.py`: confidence computed from raw first, then filtering consumes it (confidence is raw-derived; order note documented)
- [x] T2.7 `debug/visualizer.py`: raw-vs-filtered overlay (filtered solid, raw dim) + 'f' toggle; window title → Phase 2
- [x] T2.8 `tests/test_filters.py`: synthetic noisy-step signal — stationary jitter ≤ dead zone, step response < 5 frames; outlier single-reject; burst reset; dead-zone slow-drift tracking; confidence HOLD
- [x] T2.9 Blocking measurement task (carried from Phase 1): sustained ≥ 30 FPS run ≥ 60 s, hands in view, telemetry CSV; if detect_ms is the bottleneck, record it as the binding constraint before optimizing. **Resolved 2026-09-09 as a documented deviation: ≥ 30 FPS is not attainable on this machine; accepted at ~22 FPS headless (see below).**

**Measurement 2026-09-08 (15 s runs, hand in view, 1280×720):**

- Hand detection rate 202/202 frames; confidence HIGH (after fixes below).
- **Binding constraint recorded: `detect_ms` p50 ≈ 44.5 ms (mean 47.7 ms) with a hand in frame** — alone caps FPS at ~22; whole-loop FPS ≈ 15 (overlay + imshow + per-frame telemetry flush add ~10 ms). With no hand in frame detect_ms ≈ 26 ms.
- Two bugs found and fixed during measurement:
  - **Color order**: OpenCV BGR was fed to mediapipe labeled SRGB (red/blue swapped) → detection 0/76 frames. Fixed with `COLOR_BGR2RGB` (`vision/hand_tracker.py`).
  - **Rigidity reference miscalibrated**: `RIGIDITY_REFERENCE_RATIO` was 0.76; real hands measure ≈ 1.0 (mean 1.013, std 0.035) → 85% of samples at LOW confidence, freezing the filter. Recalibrated to 1.0 in `config/settings.py`.
  - **Display mirror bug**: landmarks computed on the flipped frame were drawn on the raw frame → skeleton mirrored relative to the on-screen image. `process_frame` now returns the display frame the landmarks live in.
- **Optimization needed to reach ≥ 30 FPS**: lower resolution (960×540 or 640×480) and/or threaded capture + lighter overlay are the candidates; GPU delegate is a fallback. TODO after this measurement.
- 2026-09-08 (follow-up): a 15 s re-run measured 3 FPS — caused by the laptop on **battery mode + After Effects running** (detect_ms 45 → 113 ms under throttle), not a regression. Two FPS wins already landed: background capture thread (hides grab latency behind inference) and batched telemetry CSV flushes. Filter parameters retuned same day (min_cutoff 1→2 Hz, β 0.007→5.0 view-space u/s, dead-zone slow scale 0.1→0.25) so slow finger tilts track without deforming the filtered skeleton.
- **Binding constraint confirmed and recorded (T2.9):** mediapipe 1.0.1 CPU (XNNPACK) inference is **~45 ms/frame with a hand in frame** (p50 44.5 ms, benchmarked 47 ms on saved frames) → hard ceiling ≈ 22 FPS headless, ≈ 13–15 FPS with the 720p debug overlay (overlay + imshow adds ~25 ms). Levers investigated and ruled out: GPU delegate is not compiled into this build (`GPU processing is disabled in build flags`), and input resolution is irrelevant (model resizes internally: 720p 47 ms vs 640p 56 ms). **≥ 30 FPS is not attainable on this machine with full-rate CPU inference.**
- **DECISION 2026-09-09: accepted the documented deviation at ~22 FPS headless for Phase 2** (see `docs/DECISIONS.md` D10). The 720p debug overlay is for development only; production vision → Blender is headless and UDP-only, so ~22 FPS is the real operating point. Revisit with a GPU-capable mediapipe build in Phase 10 polish.

## Exit criteria (JITTER_DESIGN §9)

- Hand still 30 s: rotation-equivalent landmark delta ≤ 0.5° peak-to-peak (checked in Phase 4 end-to-end; here: filtered jitter σ²/area bounded by dead zone radius on synthetic + live data)
- Deliberate fast motion: reaches ≥ 80% of displacement within 0.5 s of motion start (step response < 5 frames in unit tests)
- No outlier sample ever visibly moves the output (MAD gate unit tests + live overlay)

---

# Phase 3 — Gesture Recognition

## Tasks

- [x] T3.1 `gestures/definitions.py` — declarative `Gesture(name, activation, update, release, min_confirm_frames, min_release_frames)` (D7): PINCH (thumb-index distance ÷ hand_scale, hysteresis band 0.35/0.55), OPEN_PALM (extended-finger count ≥ 4 → ≤ 3 release), FIST (≤ 1 → > 2 release). Extended-finger test: tip farther from wrist than PIP × `FINGER_EXTENDED_RATIO`.
- [x] T3.2 `gestures/gesture_engine.py` — per-gesture hysteresis machine IDLE→PENDING→ACTIVE→RELEASING→IDLE with temporal confirmation (3 on / 5 off) and threshold hysteresis (§6); confidence gating: frame < MEDIUM HOLDS silently (invariant 5); no hands → immediate release; events `activated/updated/released` with `update` payload (Phase 4 anchors).
- [x] T3.3 Wire into `vision/main.py` — engine consumes FILTERED hands + confidence after filtering (invariant 2); `GestureEngine.states` rendered in the debug HUD as the gesture notice (ACTIVE green, transitional dimmed, IDLE hidden).
- [x] T3.4 `tests/test_gestures.py` — synthetic landmark sequences: flicker suppression, PINCH lifecycle + hysteresis band, release flicker, OPEN_PALM/FIST detection, LOW-confidence HOLD, no-hands release. 47 tests total passing.
- [ ] T3.5 σ-adaptive thresholds (μ + k·σ per JITTER_DESIGN §6) — deferred to the Phase 10 calibration flow; fixed thresholds calibrated live (see T3.6) are in `config/settings.py`.
- [x] T3.6 Live validation + calibration (2026-09-09) — `debug/calibrate_gestures.py` measured the pose distributions: open-palm pinch-dist p50 0.411, FIST 0.102, deliberate PINCH 0.067. Initial thresholds (0.35) sat between fist and palm → fists fired PINCH. Fixed: PINCH ON 0.22 + requires ≥1 of middle/ring/pinky extended (fist folds all three, pinch keeps them up); OPEN_PALM requires pinch-dist > 0.38 (a pinch keeps 3-4 fingers extended); band widened 0.22/0.38. Re-test verified: FIST/OPEN_PALM/PINCH segments classify 100% exclusively, HUD confirmed correct by the user.

---

# Phase 4 — Single Interaction: Rotation

## Tasks

- [x] T4.1 `interaction/rotation_controller.py` — arcball hybrid (D6): anchor on gesture activation (palm centroid + hand roll), relative deltas only; hand displacement → rotation about view X/Y, hand roll → rotation about Z. All math in the vision process (invariant 4); object never jumps on release/re-grab (invariant 3).
- [x] T4.2 Wire into `vision/main.py` — FIST anchors + rotates; `VisionSender` streams pose deltas + gesture notices over UDP (D4); `--no-udp` flag for headless/filter-only testing.
- [x] T4.3 `tests/test_rotation.py` — anchoring, displacement→delta mapping (sign conventions), roll→Z mapping, stop-freeze, re-anchor without jump. 59 tests total passing.
- [ ] T4.4 Live end-to-end validation — Blender running with the add-on listening, FIST+move rotates the target object; latency (camera→applied) ≤ 100 ms per spec §16; anchor/jump behavior over a 10-minute session. Blocked on a live Blender session (2026-09-09).
- [ ] T4.5 Two-hand mapping + INSPECT/arcball feel tuning — deferred until T4.4 validates the single-hand path.

Exit: JITTER_DESIGN §9 + feels right over 10-min session.

---

# Phase 5 — Scaling (stub)

`interaction/scale_controller.py`: two-hand distance ratio D/D0, clamped
[min,max], dead zone, smoothing. Gesture: TWO_HAND_SCALE overrides rotation.

---

# Phase 6 — Translation (stub)

`interaction/translation_controller.py`: palm-position delta → object translate,
separate gesture/mode so rotation is never accidentally triggered.

---

# Phase 7 — Selection / Grab (stub)

`interaction/selection_controller.py`: pinch → ray-pick via communication query
message (needs Blender→vision ack; first bidirectional message), pinch+move = grab.

---

# Phase 8 — Gesture State Machine hardening (stub)

Full `state_machine.py` integration across all gestures, conflict arbitration
(two gestures true simultaneously), hysteresis tuning with real session data.

---

# Phase 9 — Blender Add-on

## Tasks

- [x] T9.1 `blender_addon/gestureforge_bridge.py` — Blender 4.5 add-on (early delivery 2026-09-09): modal timer operator drains UDP at 60 Hz non-blocking, newest-wins seq filtering (mirrors `communication/receiver.py`), applies rotate/scale/translate deltas to the target object with per-channel enable + sensitivity.
- [x] T9.2 N-panel UI — target object, port, channel toggles, sensitivity, start/stop, connection status + packet counters. Runtime deps verified stdlib-only (bpy/socket/json) via AST check (D3).
- [ ] T9.3 Latency test: vision→applied ≤ 100 ms (spec §16) — needs a live Blender session (pair with T4.4).
- [ ] T9.4 `communication/protocol.py` schema-enforcement edge cases re-verified against the add-on in a real session.

---

# Phase 10 — Polish (stub)

Calibration flow (`vision/calibration.py`: neutral pose, range capture, σ
estimation → config), config UI, telemetry dashboards, performance profiling,
confidence-policy tuning, then the holographic-UI feature list from spec §28.
