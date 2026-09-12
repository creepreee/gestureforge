"""Central configuration. Every tunable lives here — no magic numbers elsewhere.

All values are initial defaults; calibration (Phase 10) and Phase 2 tuning
update them via measured data, not by hand-editing call sites.
"""

import pathlib

# --- Camera (verified in Phase 1 task T1.2; these are targets, not facts yet)
CAMERA_INDEX = 0
CAMERA_WIDTH = 1280
CAMERA_HEIGHT = 720
CAMERA_FPS = 30

# --- Hand tracking (MediaPipe HandLandmarker, Tasks API)
NUM_HANDS = 2
MIN_HAND_DETECTION_CONFIDENCE = 0.5
MIN_HAND_PRESENCE_CONFIDENCE = 0.5
MIN_TRACKING_CONFIDENCE = 0.5

# --- Filtering (see docs/JITTER_DESIGN.md for the math and rationale)
# Tuned 2026-09-08 after live runs: min_cutoff 1.0 Hz was too laggy for
# deliberate slow finger motion, and beta 0.007 added ~nothing at view-space
# speeds (fast wave ~2 units/s → +0.014 Hz). Beta is now in view-space
# units/s so speed actually raises the cutoff: 5.0 gives ~12 Hz at 2 u/s.
ONE_EURO_MIN_CUTOFF_HZ = 3.0     # lower = steadier when still. 3.0 (raised
                                 # from 2.0 on 2026-09-09): first live
                                 # end-to-end Blender test reported rotation
                                 # lag; the 2 Hz time constant (~80 ms) on
                                 # top of the ~60 ms frame period felt
                                 # sluggish. Dead zone still absorbs the
                                 # extra pass-through jitter when still.
ONE_EURO_BETA = 8.0              # view-space u/s; higher = snappier when
                                 # fast (raised from 5.0 same reason)
ONE_EURO_D_CUTOFF_HZ = 1.0       # derivative filter cutoff

NOISE_EMA_ALPHA = 0.05           # online variance window (~20 frames @30fps)
DEAD_ZONE_K_SIGMA = 2.5          # dead-zone radius = k * sigma
DEAD_ZONE_SLOW_SCALE = 0.25      # cutoff multiplier inside the dead zone
                                 # (0.1 held slow finger tilts ~1.6 s; 0.25
                                 #  tracks them in ~0.1 s while still
                                 #  suppressing per-frame jitter ~4-5x)
# Hand-level dead-zone noise floor (2026-09-09): the floor follows the
# max-joint per-frame displacement ONLY while the hand is still, and is
# frozen during motion — otherwise the EMA converges to the displacement of
# sustained constant-speed motion, the hand looks "still", the slow scale
# collapses the cutoff, and fast waves visibly deform (measured: yellow
# trailed ~100-300e-3 during steady motion). Seed from measured still-hand
# max-joint noise (p50 17e-3, p90 70e-3 at 13.7 FPS).
DEAD_ZONE_NOISE_ALPHA = 0.05     # floor EMA rate while still (~20 frames)
DEAD_ZONE_NOISE_SEED = 0.03      # initial max-joint noise floor (view units)
OUTLIER_WINDOW = 15              # rolling window for median/MAD
OUTLIER_N_MAD = 4.0              # reject if |x - median| > n * robust_sigma
# Consecutive rejects before the filter re-seeds on the raw value. Was 8
# (2026-09-08); measured 2026-09-09 on live fist/finger-fold gestures that
# sustained fast motion starved the filter for ~9 frames (~560 ms) because
# moving samples never agree with each other, so the old level-shift
# confirmation never fired — filtered fingers visibly deformed. Lowered to
# 2 the same day (trail cap ~3 frames), then to 1 on 2026-09-09: at very
# fast waves the first two rejected samples are substituted predictions
# (~155 ms hold at 13 FPS) before the re-seed snaps to truth, which users
# still saw as trailing. With 1, the second consecutive reject re-seeds
# (trail cap ~1 frame). The LOW/NONE confidence freeze is what guards
# against garbage snaps, so the burst count can be this small.
OUTLIER_BURST_RESET = 1
MAD_WARMUP = 3                   # samples before the MAD gate is trusted

# Confidence coupling (JITTER_DESIGN §3): effective cutoff multiplied by:
CONF_CUTOFF_SCALE_HIGH = 1.0
CONF_CUTOFF_SCALE_MEDIUM = 0.5   # MEDIUM -> stronger smoothing
# LOW / NONE -> output frozen (HOLD), no cutoff applies.

# A hand whose filter chains have not been updated for this long is treated as
# re-acquisition: chains reset on its next appearance (no stale-stat artifacts).
FILTER_STALE_RESET_S = 0.5

VELOCITY_K_SIGMA = 3.0           # v_min = k * sigma / dt
INTENT_CONFIRM_FRAMES = 3

# --- Gesture state machine hysteresis (JITTER_DESIGN §6, DECISIONS D7)
GESTURE_CONFIRM_FRAMES_ON = 3    # consecutive activation frames → ACTIVE
GESTURE_CONFIRM_FRAMES_OFF = 5   # consecutive release frames → IDLE

# --- Gesture definitions (Phase 3; distances normalized by hand_scale)
# Calibrated 2026-09-09 on a live pose cycle (debug/calibrate_gestures.py,
# 329-frame recording): OPEN PALM pinch-dist p50 0.411, FIST 0.102,
# deliberate PINCH 0.067. PINCH additionally requires ≥ 1 extended finger
# among middle/ring/pinky (fists pinch anatomically: thumb sits on the
# index — FIST measured 0 extended of the three, PINCH 100%) and OPEN_PALM
# additionally requires the pinch distance above the OFF threshold (a pinch
# keeps 3-4 fingers extended — only the tiny thumb-index gap distinguishes
# it from an open palm).
PINCH_DISTANCE_ON = 0.22
PINCH_DISTANCE_OFF = 0.38

# Extended-finger test: tip farther from the wrist than the PIP joint times
# this ratio (1.0 = strictly farther; straight fingers measure ~1.3-1.6,
# curled ~0.7-0.9). Counted for index/middle/ring/pinky + thumb (thumb uses
# its IP joint).
FINGER_EXTENDED_RATIO = 1.0
# OPEN_PALM / FIST hysteresis on the extended-finger count (threshold
# hysteresis + temporal confirmation together kill flicker at the boundary).
OPEN_PALM_ACTIVATE_EXTENDED = 4   # ≥ this many extended fingers → open palm
OPEN_PALM_RELEASE_EXTENDED = 3    # drop below this → palm released
FIST_ACTIVATE_EXTENDED = 1        # ≤ this many extended fingers → fist
FIST_RELEASE_EXTENDED = 2         # rise above this → fist released

# --- Interaction sensitivity (meaningful params, spec section 18)
# Rotation deltas are PER-FRAME INCREMENTS of palm displacement (not
# displacement-from-anchor): the add-on accumulates every received delta, so
# sending absolute displacement spun the object forever while the fist was
# held off-anchor (found live 2026-09-09: cube spun at insane speed with a
# still fist). With increments, the cube tracks the hand and stops when the
# hand stops. k maps a full sweep (~0.5 view units) to ~1.5 rad (~85°).
ROTATION_SENSITIVITY = 3.0       # per-frame displacement increment → radians
ROTATION_ROLL_SENSITIVITY = 1.0  # per-frame roll increment → radians about Z
ROTATION_MAX_DELTA = 0.2         # per-frame clamp (rad): a tracking glitch
                                 # can never fling the object
# Rotation dead zone (JITTER_DESIGN §2: the object sees ≈ zero delta while
# the hand is still). 2026-09-09 live test: near-static hands still rotated
# the object — the filter's dead zone slow-follows drift instead of zeroing
# it. The controller now zeroes output while the palm is within this radius
# of the anchor and re-anchors slowly inside it (real drift never
# accumulates into a jump on re-grab). Palm centroid averages 5 joints, so
# its still-noise (p50 ~10e-3) is well under this radius.
ROTATION_DEAD_ZONE = 0.03        # view units
ROTATION_DEAD_ZONE_REANCHOR = 0.1  # anchor follow rate inside the zone
SCALE_SENSITIVITY = 1.0
SCALE_MIN = 0.2
SCALE_MAX = 5.0
SCALE_DEAD_ZONE_RATIO = 0.02
TRANSLATION_SENSITIVITY = 1.0

# --- Communication (UDP, localhost; DECISIONS D4)
UDP_SEND_IP = "127.0.0.1"
UDP_SEND_PORT = 9870
UDP_RECEIVE_PORT = 9871          # future Blender -> vision messages

# --- Confidence policy (DECISIONS D9 + D9a fallback)
# Visibility thresholds per landmark-mean; see vision/confidence.py
CONF_HIGH_CUTOFF = 0.8          # mean visibility >= this → HIGH
CONF_MEDIUM_CUTOFF = 0.5        # mean visibility >= this → MEDIUM, else LOW
CONF_LOW_CUTOFF = 0.3           # per-landmark "weak" visibility cutoff

# Geometric fallback (D9a: mediapipe 1.0.1 provides no visibility scores)
# Reference ratio wrist→middle-MCP / wrist→index-MCP. Both joints are ~one
# palm-length from the wrist, so the ratio is ~1.0; the original 0.76
# (2026-09-07) was a mis-calibration that kept real hands at LOW confidence
# (85% of samples >30% off). Re-measured 2026-09-08 on a live right hand:
# mean 1.013, std 0.035. Re-calibrate in Phase 10 calibration flow.
RIGIDITY_REFERENCE_RATIO = 0.936  # 3D wrist→middle-MCP / wrist→index-MCP (calibrated live 2026-09-12)
RIGIDITY_ERROR_MEDIUM = 0.10     # ratio deviation > 10% → at most MEDIUM (old 0.15 tripped on palm tilt)
RIGIDITY_ERROR_LOW = 0.30        # ratio deviation > 30% → LOW

# --- Model assets
PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "hand_landmarker.task"

DEFAULT_FPS = 30.0               # dt fallback before the second frame arrives
