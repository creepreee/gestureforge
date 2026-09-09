"""Filtering stack (Phase 2) — implements docs/JITTER_DESIGN.md §1–§5.

Layer order per coordinate (see RobustOneEuro.update):

    raw x ──► MAD outlier gate ──► online σ estimate ──► adaptive dead zone
              (§4: reject/           (§1: EMA variance)   (§2: hysteresis-style,
               substitute/burst)                          follows slowly inside)
          ──► One Euro Filter with confidence-coupled cutoff (§3) ──► filtered x

Design notes:

- **Formula correction (2026-09-07):** the smoothing factor is the canonical
  One Euro discretization `α = 2π·f_c·dt / (2π·f_c·dt + 1)` (JITTER_DESIGN §3
  as originally written had the ratio inverted, which yields α→1, i.e. no
  smoothing at all; a dated correction note is in that doc).
- **Dead zone is hysteresis-style, not hard clipping** (§2): inside the radius
  the output follows the input with a very low cutoff, so slow real drift is
  still tracked over seconds while per-frame noise ≈ zero. The zone center is
  the filter's own output, so it re-anchors continuously without jumps.
- **Confidence coupling** (§3 / DECISIONS D9): MEDIUM multiplies the cutoff by
  CONF_CUTOFF_SCALE_MEDIUM (more smoothing); LOW/NONE freeze the output
  entirely (HOLD). While frozen, the gate and σ estimator keep consuming raw
  data so statistics stay current, and a genuine re-acquisition trips the
  burst reset — the filter snaps to truth at resume instead of fighting it.
- **Burst reset on consecutive rejects** (§4): a single gate-rejected sample
  is a spike → substituted by the prediction. Once `OUTLIER_BURST_RESET`
  consecutive samples are rejected, the deviation is real motion (a fold, a
  wave — consecutive samples *disagree* while moving, so an agreement check
  starves the filter; measured 2026-09-09: fist/finger-fold lag up to
  300 ms) → the chain re-seeds on the new level immediately. The confidence
  freeze (LOW/NONE output never moves) is what protects against garbage
  snaps, so the burst count can be tiny (2).
- Pure numpy/math — no cv2/mediapipe imports, so unit tests run headless.
"""

from __future__ import annotations

import math
from collections import deque
from typing import Dict, List, Optional, Tuple

import numpy as np

from config import settings
from vision.frame import Confidence, HandFrame


def _alpha(dt: float, cutoff_hz: float) -> float:
    """Canonical One Euro smoothing factor for cutoff `cutoff_hz` at period dt.

    α = 2π·f_c·dt / (2π·f_c·dt + 1)   ∈ (0, 1)
    """
    r = 2.0 * math.pi * max(cutoff_hz, 1e-6) * dt
    return r / (r + 1.0)


class OneEuroFilter:
    """Scalar One Euro Filter (JITTER_DESIGN §3).

    Speed-adaptive low-pass: `cutoff = min_cutoff + β·|d̂|`, where d̂ is the
    low-pass-filtered derivative of the (already filtered) signal.
    """

    def __init__(
        self,
        min_cutoff: float = None,
        beta: float = None,
        d_cutoff: float = None,
    ):
        self.min_cutoff = (
            settings.ONE_EURO_MIN_CUTOFF_HZ if min_cutoff is None else min_cutoff
        )
        self.beta = settings.ONE_EURO_BETA if beta is None else beta
        self.d_cutoff = (
            settings.ONE_EURO_D_CUTOFF_HZ if d_cutoff is None else d_cutoff
        )
        self._x_hat: Optional[float] = None
        self._d_hat: float = 0.0

    def reset(self, x: float = 0.0) -> None:
        """Re-seed on the given value (burst reset / re-acquisition)."""
        self._x_hat = x
        self._d_hat = 0.0

    @property
    def speed(self) -> float:
        """Latest filtered speed estimate (units/s)."""
        return self._d_hat

    def predict(self, dt: float) -> float:
        """Constant-velocity prediction x̂ + d̂·τ̂ without mutating state."""
        if self._x_hat is None:
            return 0.0
        return self._x_hat + self._d_hat * dt

    def __call__(self, x: float, dt: float, cutoff_scale: float = 1.0) -> float:
        """Filter one sample; dt in seconds; returns the filtered value."""
        if self._x_hat is None:
            self._x_hat = x
            return x

        dx = (x - self._x_hat) / dt
        a_d = _alpha(dt, self.d_cutoff)
        self._d_hat = a_d * dx + (1.0 - a_d) * self._d_hat

        cutoff = cutoff_scale * (self.min_cutoff + self.beta * abs(self._d_hat))
        a = _alpha(dt, cutoff)
        self._x_hat = a * x + (1.0 - a) * self._x_hat
        return self._x_hat


class SigmaEstimator:
    """Online noise σ estimate via exponential moving variance (§1).

    Tracks the deviation of raw samples from a slow EMA mean:
        var_t = (1-α)·var_{t-1} + α·(x_t - x̄_t)²,   σ_t = √var_t
    """

    def __init__(self, alpha: float = None):
        self.alpha = settings.NOISE_EMA_ALPHA if alpha is None else alpha
        self._mean: Optional[float] = None
        self._var = 0.0

    def reset(self, x: float = 0.0) -> None:
        self._mean = x
        self._var = 0.0

    @property
    def sigma(self) -> float:
        return math.sqrt(max(self._var, 0.0))

    def update(self, x: float) -> float:
        """Consume one sample, return the current σ estimate."""
        if self._mean is None:
            self._mean = x
            return 0.0
        dev = x - self._mean
        self._mean += self.alpha * dev
        self._var = (1.0 - self.alpha) * self._var + self.alpha * dev * dev
        return self.sigma


class MADOutlierGate:
    """Rolling median/MAD outlier gate (§4) — reject, don't clamp.

    A sample is an outlier when |x − median| > n_mad · 1.4826 · MAD over a
    short rolling window. The gate only advises; the caller decides between
    substitution (single outlier) and a burst reset (sustained deviation).
    """

    def __init__(
        self,
        window: int = None,
        n_mad: float = None,
        warmup: int = None,
    ):
        self._buf: deque = deque(
            maxlen=settings.OUTLIER_WINDOW if window is None else window
        )
        self.n_mad = settings.OUTLIER_N_MAD if n_mad is None else n_mad
        self.warmup = settings.MAD_WARMUP if warmup is None else warmup

    def clear(self, x: float = 0.0) -> None:
        self._buf.clear()
        self._buf.append(x)

    def robust_sigma(self) -> float:
        """Robust sigma (1.4826·MAD) of the current window, with a tiny floor
        so a flat window never divides by zero."""
        if len(self._buf) < 2:
            return 0.0
        buf = np.asarray(self._buf, dtype=np.float64)
        med = float(np.median(buf))
        mad = float(np.median(np.abs(buf - med)))
        return max(1.4826 * mad, 1e-9)

    def is_outlier(self, x: float) -> bool:
        """True if x deviates too far from the rolling median."""
        if len(self._buf) < self.warmup:
            return False  # not enough history to judge
        return abs(x - float(np.median(self._buf))) > self.n_mad * self.robust_sigma()

    def push(self, x: float) -> None:
        self._buf.append(x)


class RobustOneEuro:
    """Full per-coordinate chain: MAD gate → σ → dead zone → One Euro + D9.

    One instance per landmark coordinate. See module docstring for the stage
    order and the freeze/burst-reset semantics.
    """

    def __init__(self):
        self._one_euro = OneEuroFilter()
        self._sigma_est = SigmaEstimator()
        self._gate = MADOutlierGate()
        self._outlier_run = 0
        self._deadzone_center: Optional[float] = None
        self._last_output: Optional[float] = None

    def reset(self, x: float = 0.0) -> None:
        """Full re-seed (burst reset / re-acquisition / stale hand)."""
        self._one_euro.reset(x)
        self._sigma_est.reset(x)
        self._gate.clear(x)
        self._outlier_run = 0
        self._deadzone_center = x
        self._last_output = x

    @property
    def sigma(self) -> float:
        return self._sigma_est.sigma

    @property
    def last_output(self) -> Optional[float]:
        return self._last_output

    def __call__(
        self,
        x: float,
        dt: float,
        confidence: Confidence,
        dz_scale_override: Optional[float] = None,
    ) -> float:
        """Convenience alias for `update` (used by HandFilter)."""
        return self.update(x, dt, confidence, dz_scale_override)

    def update(
        self,
        x: float,
        dt: float,
        confidence: Confidence,
        dz_scale_override: Optional[float] = None,
    ) -> float:
        """Consume one raw sample; return the filtered value (or HOLD).

        `dz_scale_override` lets HandFilter share one dead-zone decision
        across all 63 chains of a hand (rigid-skeleton fix, 2026-09-08):
        when any joint moves beyond the hand's noise radius, every chain
        follows at full speed; when the hand is still, all slow-follow
        together. Without it, each coordinate's own dead zone makes noisy
        joints (fingertips) lag while the wrist moves — fingers deform.
        """
        dt = max(dt, 1e-4)  # guard against clock hiccups

        if self._last_output is None:  # very first sample: seed, pass through
            self.reset(x)
            return x

        # --- §4 MAD outlier gate -------------------------------------------
        rejected = self._gate.is_outlier(x)
        reseed_value: Optional[float] = None

        if rejected:
            self._outlier_run += 1
            if self._outlier_run > settings.OUTLIER_BURST_RESET:
                # Consecutive rejects are real motion, not noise: during a
                # fast fold the samples disagree with each other (they are
                # moving), so waiting for agreement starves the filter until
                # the burst — fingers visibly deformed (2026-09-09). Reset
                # instead of fighting it (§4). The confidence freeze protects
                # the output against garbage snaps while confidence is low.
                reseed_value = x
        else:
            self._outlier_run = 0

        if reseed_value is not None:
            frozen = self._last_output
            self.reset(reseed_value)
            if confidence < Confidence.MEDIUM:
                # D9: LOW/NONE freezes the output — the reseed only refreshes
                # statistics; output re-anchors when confidence restores.
                self._last_output = frozen
                return frozen
            return reseed_value

        # Rejected samples are replaced by the constant-velocity prediction,
        # so a single spike never moves the output (§4).
        x_used = self._one_euro.predict(dt) if rejected else x
        self._gate.push(x_used)

        # --- §1 online σ estimate (on the gated value) ---------------------
        sigma = self._sigma_est.update(x_used)

        # --- §3 confidence coupling ----------------------------------------
        if confidence < Confidence.MEDIUM:
            # LOW / NONE → HOLD: freeze output. Gate and σ keep consuming raw
            # data above, so a re-acquisition trips the burst reset and the
            # filter is already re-seeded when control resumes.
            return self._last_output

        # --- §2 adaptive dead zone (hysteresis-style) ----------------------
        if dz_scale_override is None:
            delta = x_used - self._deadzone_center
            r_dead = settings.DEAD_ZONE_K_SIGMA * sigma
            if abs(delta) <= r_dead:
                # Inside the zone: follow very slowly so slow real drift stays
                # trackable over seconds while per-frame noise ≈ zero.
                dz_scale = settings.DEAD_ZONE_SLOW_SCALE
            else:
                dz_scale = 1.0
        else:
            # Hand-level decision from HandFilter (rigid-skeleton fix).
            dz_scale = dz_scale_override

        if confidence == Confidence.MEDIUM:
            conf_scale = settings.CONF_CUTOFF_SCALE_MEDIUM
        else:
            conf_scale = settings.CONF_CUTOFF_SCALE_HIGH

        y = self._one_euro(x_used, dt, cutoff_scale=dz_scale * conf_scale)

        # Dead-zone center follows the output → re-anchors continuously,
        # no hard clipping, no jumps (§2).
        self._deadzone_center = y
        self._last_output = y
        return y


class HandFilter:
    """Per-hand filtering orchestrator: fills `Frame.filtered_hands`.

    Chains are keyed by handedness label (stable across frames) and reset if
    that hand has not been seen for `FILTER_STALE_RESET_S` — stale σ/MAD
    statistics must never leak into a re-acquired hand.
    """

    def __init__(self):
        # handedness label -> (list of 21×3 chains, last seen timestamp_ms)
        self._chains: Dict[str, List[RobustOneEuro]] = {}
        self._last_seen_ms: Dict[str, int] = {}
        # hand-level state for the shared dead-zone decision:
        # previous RAW landmarks and the still-noise floor of max joint
        # displacement (frozen during motion, follows noise while still).
        self._last_raw: Dict[str, np.ndarray] = {}
        self._noise_floor: Dict[str, float] = {}

    def reset(self) -> None:
        self._chains.clear()
        self._last_seen_ms.clear()
        self._last_raw.clear()
        self._noise_floor.clear()

    def _chains_for(self, handedness: str, timestamp_ms: int) -> List[RobustOneEuro]:
        chains = self._chains.get(handedness)
        last_seen = self._last_seen_ms.get(handedness)
        stale = (
            chains is not None
            and last_seen is not None
            and (timestamp_ms - last_seen) > settings.FILTER_STALE_RESET_S * 1000
        )
        if chains is None or stale:
            chains = [RobustOneEuro() for _ in range(21 * 3)]
            self._chains[handedness] = chains
            self._last_raw.pop(handedness, None)
            self._noise_floor.pop(handedness, None)
        self._last_seen_ms[handedness] = timestamp_ms
        return chains

    def _hand_dz_scale(self, handedness: str, raw_landmarks: np.ndarray) -> float:
        """Shared dead-zone scale for a whole hand (rigid-skeleton fix).

        Hand motion = max joint displacement from the previous RAW frame. The
        noise reference is a floor that follows the displacement noise ONLY
        while the hand is still and is FROZEN during motion — an EMA that
        chases motion converges to the displacement of sustained
        constant-speed motion, the hand looks "still", the slow scale
        collapses the cutoff, and fast waves visibly deform (measured
        2026-09-09). If motion exceeds the noise radius, every chain follows
        at full speed, so noisy fingertips never lag behind the wrist.
        """
        prev = self._last_raw.get(handedness)
        delta = 0.0
        if prev is not None:
            delta = float(
                np.max(np.linalg.norm(raw_landmarks[:, :2] - prev[:, :2], axis=1))
            )
        self._last_raw[handedness] = raw_landmarks.copy()

        floor = self._noise_floor.get(handedness, settings.DEAD_ZONE_NOISE_SEED)
        if delta <= settings.DEAD_ZONE_K_SIGMA * floor:
            # still: the floor follows the displacement noise (adapts to
            # hand distance from the camera).
            alpha = settings.DEAD_ZONE_NOISE_ALPHA
            floor = (1.0 - alpha) * floor + alpha * delta
        # moving: floor stays frozen — motion must never raise the noise
        # estimate.
        self._noise_floor[handedness] = floor
        if delta <= settings.DEAD_ZONE_K_SIGMA * floor:
            return settings.DEAD_ZONE_SLOW_SCALE
        return 1.0

    def update(
        self,
        hands: List[HandFrame],
        dt: float,
        confidences: List[Confidence],
        timestamp_ms: int,
    ) -> List[HandFrame]:
        """Filter one frame's hands; dt in seconds (default before frame 2)."""
        if dt is None or dt <= 0.0:
            dt = 1.0 / settings.DEFAULT_FPS

        out: List[HandFrame] = []
        for i, hand in enumerate(hands):
            conf = confidences[i] if i < len(confidences) else Confidence.NONE
            chains = self._chains_for(hand.handedness, timestamp_ms)
            dz_scale = self._hand_dz_scale(hand.handedness, hand.landmarks)

            filtered = np.empty_like(hand.landmarks)
            flat_in = hand.landmarks.reshape(-1)
            flat_out = filtered.reshape(-1)
            for j, chain in enumerate(chains):
                flat_out[j] = chain(
                    float(flat_in[j]), dt, conf, dz_scale_override=dz_scale
                )

            out.append(
                HandFrame(
                    landmarks=filtered,
                    visibility=hand.visibility,   # carried through unchanged
                    hand_scale=max(hand.hand_scale, 1e-6),
                    handedness=hand.handedness,
                    score=hand.score,
                )
            )
        return out
