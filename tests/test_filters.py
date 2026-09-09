"""Unit tests for the Phase 2 filtering stack (T2.8).

Covers the JITTER_DESIGN §9 exit criteria on synthetic signals:

- stationary jitter bounded by the dead zone (noise invisible when still)
- step response < 5 frames (intent is immediate)
- single outlier sample never moves the output (MAD gate)
- sustained inconsistent rejects trip the burst reset
- slow real drift inside the dead zone stays trackable
- LOW/NONE confidence freezes the output (HOLD)

Plus HandFilter orchestration: per-handedness chains, same order/shape out,
and stale-hand re-acquisition reset.
"""

import numpy as np
import pytest

from config import settings
from vision.filters import (
    HandFilter,
    MADOutlierGate,
    OneEuroFilter,
    RobustOneEuro,
    SigmaEstimator,
)
from vision.frame import Confidence, HandFrame

DT = 1.0 / settings.DEFAULT_FPS  # 30 FPS


# ------------------------------------------------------------------ helpers

def _run(chain, samples, conf=Confidence.HIGH, dt=DT):
    """Feed `samples` (iterable of floats) through `chain`, return outputs."""
    return [chain(float(x), dt, conf) for x in samples]


def _make_hand(handedness="Right", value=0.5, seed=0):
    """Synthetic HandFrame with all landmarks at `value` on the x axis."""
    lm = np.zeros((21, 3), dtype=np.float32)
    lm[:, 0] = value
    return HandFrame(
        landmarks=lm,
        visibility=np.full(21, np.nan, dtype=np.float32),
        hand_scale=1.0,
        handedness=handedness,
        score=0.99,
    )


# ------------------------------------------------------------- one euro (T2.1)

def test_one_euro_smooths_noise_and_follows_step():
    f = OneEuroFilter()
    rng = np.random.default_rng(0)
    noisy = [0.5 + 0.02 * rng.standard_normal() for _ in range(200)]
    out = _run(f, noisy)
    assert np.std(out[100:]) < np.std(noisy[100:])
    # a genuine step still reaches the new level
    out2 = _run(OneEuroFilter(min_cutoff=5.0), [0.0] * 50 + [1.0] * 50)
    assert out2[-1] > 0.95


# ------------------------------------------------- sigma estimator (T2.2)

def test_sigma_estimator_converges_to_noise_std():
    est = SigmaEstimator(alpha=0.05)
    rng = np.random.default_rng(1)
    for _ in range(300):
        est.update(0.5 + 0.02 * rng.standard_normal())
    assert 0.01 < est.sigma < 0.03  # within ~2x of true σ=0.02


def test_sigma_reset():
    est = SigmaEstimator()
    for _ in range(100):
        est.update(1.0)
    est.reset(5.0)
    assert est.sigma == 0.0


# -------------------------------------------------------------- MAD gate (T2.4)

def test_mad_gate_rejects_true_outlier_accepts_normal():
    gate = MADOutlierGate()
    for _ in range(settings.OUTLIER_WINDOW):
        gate.push(0.5)
    assert not gate.is_outlier(0.5)
    assert gate.is_outlier(2.0)


def test_mad_gate_warmup_never_rejects():
    gate = MADOutlierGate()
    gate.push(0.5)
    gate.push(0.5)
    assert not gate.is_outlier(100.0)  # not enough history yet


# ------------------------------------------------- RobustOneEuro (T2.3/T2.4/T2.5)

def test_stationary_jitter_bounded_by_dead_zone():
    """Hand still: filtered jitter ≪ raw jitter and bounded by the dead-zone
    radius (k·σ of the raw noise) — JITTER_DESIGN §9's synthetic check."""
    chain = RobustOneEuro()
    rng = np.random.default_rng(2)
    raw = [0.5 + 0.005 * rng.standard_normal() for _ in range(300)]
    out = _run(chain, raw)
    tail_raw = np.std(raw[200:])
    tail_out = np.std(out[200:])
    assert tail_out < 0.5 * tail_raw           # noise visibly suppressed
    r_dead = settings.DEAD_ZONE_K_SIGMA * tail_raw
    dev = np.max(np.abs(np.asarray(out[200:]) - 0.5))
    assert dev < r_dead + 0.005                # stays inside the dead zone


def test_step_response_within_five_frames():
    """Deliberate fast motion reaches ≥80% of displacement in < 5 frames."""
    chain = RobustOneEuro()
    out = _run(chain, [0.0] * 30 + [1.0] * 10)
    step_idx = 30
    reached = next(
        i for i, y in enumerate(out) if i >= step_idx and y >= 0.8 * 1.0
    )
    assert reached - step_idx < 5


def test_single_outlier_never_moves_output():
    chain = RobustOneEuro()
    out = _run(chain, [0.0] * 30 + [0.9] + [0.0] * 20)
    # the spike frame and everything after stays near the truth
    assert all(abs(y) < 0.05 for y in out[30:])


def test_burst_reset_recovers_from_sustained_rejects():
    """k_burst+ inconsistent rejects reset the filter to the raw value."""
    chain = RobustOneEuro()
    # warmup flat, then far jumps that never agree with each other (so the
    # level-shift confirmation never fires), then a clean settle signal.
    garbage = [1.0, -1.0, 0.8, -0.9, 1.1, -0.7, 1.0, -1.0, 0.9]  # 9 rejects
    # settle window: near the target the dead zone follows at a very low
    # cutoff, so give it time to converge back to the truth (no lockout)
    samples = [0.0] * 30 + garbage + [0.5] * 120
    out = _run(chain, samples)
    # Rejects happen on garbage indices 30..38; the 9th (run > BURST_RESET=8)
    # re-seeds the filter to the raw value — a visible snap, not a fight.
    reset_idx = 30 + settings.OUTLIER_BURST_RESET
    assert out[reset_idx] == samples[reset_idx]
    # before the reset, output stayed near the truth instead of chasing garbage
    assert all(abs(y) < 0.1 for y in out[30:reset_idx])
    # and once the signal settles the filter tracks it again (no lockout)
    assert abs(out[-1] - 0.5) < 0.15


def test_fast_wave_tracks_without_deadzone_crawl():
    """Sustained constant-speed motion must NOT be classified as 'still'.

    Regression for the 2026-09-09 live measurement: the hand-level motion
    EMA converged to the displacement of a steady wave, so `delta <=
    k*ema` turned true mid-motion, the 0.25 slow scale collapsed the
    cutoff, and the yellow trailed the white by 100-300e-3 during fast
    waves. The noise floor is now frozen during motion.
    """
    hf = HandFilter()
    ts = 1000
    base = np.zeros((21, 3), dtype=np.float32)
    base[:, 0] = 0.0
    base[:, 1] = np.linspace(-0.2, 0.3, 21)
    vis = np.full(21, np.nan, dtype=np.float32)
    # warmup: hand still (dead-zone noise floor adapts down)
    for i in range(60):
        hand = HandFrame(base.copy(), vis, 1.0, "Right", 0.99)
        hf.update([hand], DT, [Confidence.HIGH], ts + i)
    # then a fast steady wave: 0.1 view units/frame (3 u/s at 30 FPS)
    moved = None
    for i in range(40):
        moved = base.copy()
        moved[:, 0] += 0.1 * (i + 1)
        hand = HandFrame(moved.copy(), vis, 1.0, "Right", 0.99)
        filtered = hf.update([hand], DT, [Confidence.HIGH], ts + 60 + i)[0]
    # yellow must track the wrist closely (crawl would leave it ~0.1+ behind
    # with the slow scale permanently engaged)
    lag = abs(filtered.landmarks[0, 0] - moved[0, 0])
    assert lag < 0.1, f"wrist lag {lag:.3f} — dead zone likely still engaged"
    # shape stays rigid: wrist-relative distances preserved
    raw_d = np.linalg.norm(moved[:, :2] - moved[0:1, :2], axis=1)
    filt_d = np.linalg.norm(
        filtered.landmarks[:, :2] - filtered.landmarks[0:1, :2], axis=1
    )
    assert np.max(np.abs(filt_d - raw_d)) < 0.05


def test_fast_continuous_motion_is_not_starved_by_gate():
    """Sustained fast motion (a fold/ramp) is followed, not gated away.

    Regression for the 2026-09-09 live observation: a fast finger fold
    produces consecutive rejected samples that DISAGREE with each other
    (they are moving), so an agreement-based level-shift confirmation never
    fired and the output sat at the stale prediction until the burst reset
    (~9 frames — fingers visibly deformed). The burst reset must fire after
    a few consecutive rejects so the ramp is tracked within a small lag.
    """
    chain = RobustOneEuro()
    ramp = [0.08 * i for i in range(1, 7)]       # 0.08..0.48, fast fold
    samples = [0.0] * 30 + ramp + [0.48] * 60
    out = _run(chain, samples)
    # during the ramp, output trails the raw by at most 3 frames
    for i, y in enumerate(out[30:30 + len(ramp)]):
        assert abs(y - ramp[i]) < 0.15 or i <= 2
    # once the fold holds, output converges to the new level quickly
    assert abs(out[30 + len(ramp) + 4] - 0.48) < 0.05


def test_dead_zone_slow_drift_stays_trackable():
    """Slow real drift inside the dead zone is followed, not swallowed."""
    chain = RobustOneEuro()
    n = 300
    samples = [0.5 + 0.0005 * i for i in range(n)]  # 0.15 total drift
    out = _run(chain, samples)
    final_in, final_out = samples[-1], out[-1]
    assert final_out > 0.5 + 0.5 * (final_in - 0.5)   # tracks > half the drift
    assert final_out < final_in + 0.01                # no overshoot
    # strictly increasing while still — output follows the drift monotonically
    assert all(b > a for a, b in zip(out[50:], out[51:]))


def test_low_confidence_freezes_output_hold():
    chain = RobustOneEuro()
    out = _run(chain, [0.0] * 20, conf=Confidence.HIGH)
    frozen = out[-1]
    # feed a large jump while LOW — output must not move at all
    held = _run(chain, [1.0] * 10, conf=Confidence.LOW)
    assert all(y == frozen for y in held)


def test_none_confidence_also_holds():
    chain = RobustOneEuro()
    out = _run(chain, [0.0] * 20, conf=Confidence.HIGH)
    frozen = out[-1]
    held = _run(chain, [0.7] * 5, conf=Confidence.NONE)
    assert all(y == frozen for y in held)


def test_medium_confidence_smooths_more_than_high():
    rng = np.random.default_rng(3)
    raw = [0.5 + 0.01 * rng.standard_normal() for _ in range(300)]
    high_out = _run(RobustOneEuro(), raw, conf=Confidence.HIGH)
    med_out = _run(RobustOneEuro(), raw, conf=Confidence.MEDIUM)
    assert np.std(med_out[200:]) < np.std(high_out[200:])


# ----------------------------------------------------------- HandFilter (T2.5)

def test_hand_filter_preserves_order_shape_and_handedness():
    hf = HandFilter()
    hands = [_make_hand("Right", value=0.5), _make_hand("Left", value=-0.5)]
    filtered = hf.update(hands, dt=DT, confidences=[Confidence.HIGH] * 2, timestamp_ms=1000)
    assert len(filtered) == 2
    for raw_h, fh in zip(hands, filtered):
        assert fh.handedness == raw_h.handedness
        assert fh.landmarks.shape == (21, 3)
        assert fh.score == raw_h.score


def test_hand_filter_chains_are_keyed_by_handedness():
    hf = HandFilter()
    ts = 1000
    hf.update([_make_hand("Right", value=0.0)], DT, [Confidence.HIGH], ts)
    chains_right = hf._chains["Right"]
    # a Left hand uses its own chains
    hf.update([_make_hand("Left", value=0.0)], DT, [Confidence.HIGH], ts + 1)
    assert hf._chains["Left"] is not chains_right


def test_stale_hand_resets_chains_on_reacquisition():
    hf = HandFilter()
    ts = 1000
    hf.update([_make_hand("Right", value=0.0)], DT, [Confidence.HIGH], ts)
    # hand disappears, then returns much later at a very different place:
    # fresh chains → output equals raw immediately (no stale-stat lag)
    ts_far = ts + int(settings.FILTER_STALE_RESET_S * 1000) + 1
    fresh_hand = _make_hand("Right", value=0.8)
    filtered = hf.update([fresh_hand], DT, [Confidence.HIGH], ts_far)
    assert np.allclose(filtered[0].landmarks, fresh_hand.landmarks)


def test_hand_filter_missing_confidence_defaults_to_none():
    hf = HandFilter()
    hand = _make_hand("Right", value=0.5)
    filtered = hf.update([hand], DT, confidences=[], timestamp_ms=1000)
    assert np.allclose(filtered[0].landmarks, hand.landmarks)


def test_hand_filter_keeps_skeleton_rigid_during_motion():
    """Constant-velocity hand motion must not deform the filtered skeleton.

    Regression for the 2026-09-08 live observation: with per-coordinate dead
    zones, noisy fingertips lagged behind the wrist and the filtered skeleton
    stretched. The hand-level shared dead-zone decision keeps inter-joint
    distances (wrist→joint) close to the raw ones during motion.
    """
    hf = HandFilter()
    ts = 1000
    base = np.zeros((21, 3), dtype=np.float32)
    base[:, 0] = 0.5
    base[:, 1] = np.linspace(-0.2, 0.3, 21)  # spread joints so distances matter
    vis = np.full(21, np.nan, dtype=np.float32)
    # warmup: hand still
    for i in range(60):
        hand = HandFrame(base.copy(), vis, 1.0, "Right", 0.99)
        hf.update([hand], DT, [Confidence.HIGH], ts + i)
    # then move the whole hand at constant velocity in x
    moved = None
    for i in range(60):
        moved = base.copy()
        moved[:, 0] += 0.002 * (i + 1)
        hand = HandFrame(moved.copy(), vis, 1.0, "Right", 0.99)
        filtered = hf.update([hand], DT, [Confidence.HIGH], ts + 60 + i)[0]
    # wrist-relative distances must match between raw and filtered
    raw_d = np.linalg.norm(moved[:, :2] - moved[0:1, :2], axis=1)
    filt_d = np.linalg.norm(
        filtered.landmarks[:, :2] - filtered.landmarks[0:1, :2], axis=1
    )
    assert np.max(np.abs(filt_d - raw_d)) < 0.05