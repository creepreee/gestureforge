# Jitter Design — the mathematical core

This is the heart of the project (spec §2, §3, §17). Goal: **noise is invisible, intent is immediate.**

## 1. Noise model

Hand-still landmark readings are signal + approximately Gaussian noise:

```
x_t = x_true + ε_t,   ε ~ N(0, σ²)
```

σ is **not constant**: it grows with hand distance from camera (smaller hand in
image = more landmark noise) and drops with tracking confidence. So σ is
estimated continuously, not assumed.

**Online σ estimate** via exponential moving variance (robust variant uses MAD):

```
var_t = (1-α_var)·var_{t-1} + α_var·(x_t - x̄_t)²
σ_t   = sqrt(var_t)
```

with `α_var ≈ 0.05` (≈ 20-frame effective window at 30 FPS).

## 2. Dead zone (adaptive, not magic number)

Dead-zone radius scales with measured noise:

```
r_dead = k_dead · σ_t        (k_dead ≈ 2.5–3 → ~99% of noise inside dead zone)
```

Implementation is **hysteresis-style**, not hard clipping:
- Inside dead zone: anchor follows the input slowly (very low cutoff) so slow
  real drift is still trackable over seconds; object sees ≈ zero delta.
- Outside: normal tracking.

This avoids the classic dead-zone failure where real slow motion is swallowed.

## 3. One Euro Filter (primary filter — why this one)

Chosen over plain EMA because a fixed EMA forces one trade-off: heavy smoothing
kills jitter but adds lag; light smoothing stays responsive but jitters. One Euro
adapts its cutoff to speed:

```
τ̂_t   = 1 / fps                              # seconds per sample
dx_t   = (x_t - x̂_{t-1}) / τ̂_t               # estimated speed (units/s)
a_t    = 1 / (1 + τ̂_t / (2π · τ_d))          # smoothing factor for derivative
d̂_t    = a_t·dx_t + (1-a_t)·d̂_{t-1}
cutoff = min_cutoff + β·|d̂_t|                # speed-dependent cutoff [Hz]
α_t    = 1 / (1 + τ̂_t / (2π · cutoff))
x̂_t    = α_t·x_t + (1-α_t)·x̂_{t-1}
```

(Correction 2026-09-07: the τ̂ line previously read `1 / max(fps, 1)`, which is
unit-broken — fps is in Hz, so max(fps,1) clamps to ≥1 s-per-sample and α→1
(zero smoothing). The correct τ̂ is simply 1/fps; a floor belongs on fps, not
on τ̂.)

Parameters (per config, not magic numbers):
- `min_cutoff` (Hz): lower ⇒ steadier when still. 2.0 (raised from 1.0 on
  2026-09-08: 1.0 Hz lagged deliberate slow finger motion visibly).
- `β`: higher ⇒ snappier when fast. **Correction 2026-09-08:** β is expressed
  in view-space units/s — the original 0.007 added ≈0.02 Hz at realistic
  hand speeds (~2 units/s), making the cutoff effectively constant. β = 5.0
  gives ≈12 Hz at 2 units/s while adding nothing at jitter speeds.
- `d_cutoff` = 1.0 Hz (derivative filter, standard).

**Confidence coupling** (spec §16): effective cutoff is multiplied by confidence
factor — MEDIUM confidence lowers cutoff (more smoothing), LOW confidence freezes
output entirely (HOLD state).

## 4. Outlier rejection (MAD gate, not clamping)

Maintain a rolling median `m_t` and MAD over a short window (w ≈ 15):

```
MAD_t = median(|x_i - m_t|),  robust σ_r ≈ 1.4826·MAD_t
reject x_t if |x_t - m_t| > n_mad·σ_r        (n_mad ≈ 4)
```

On rejection: substitute prediction `x̂_{t-1} + d̂_{t-1}·τ̂_t` for that sample and
increment `outlier_count`. If `outlier_count > k_burst`, assume real fast motion
(or re-acquisition) and **reset the filter to the raw value** instead of
fighting it — otherwise legit jumps get swallowed forever.

**Correction 2026-09-09 (measured):** `k_burst = 2` (reset fires on the 3rd
consecutive reject), not 8. A live fist/fold measurement showed that during
sustained fast motion the rejected samples *disagree* with each other (the
hand is moving), so an agreement-based confirmation never fires and the
output sits on stale predictions for ~9 frames (~560 ms) — filtered fingers
visibly deformed. After the fix: 13 divergence events (max 5 frames) → 4
(max 3 frames) in a 30 s gesture-mix run. The burst count can be this small
because the LOW/NONE confidence freeze already prevents garbage snaps: a
re-seed only reaches the output when confidence ≥ MEDIUM.

## 5. Velocity & intent detection

Intent = sustained directional motion, not any change:

```
v_t = filtered derivative (from One Euro d̂_t)
intent if |v_t| > v_min for ≥ n_intent frames   (v_min derived from σ: v_min = k_v·σ_t/τ̂)
```

Micro-tremor (0.500→0.503→0.498…) produces v below threshold; deliberate motion
(0.50→0.52→0.56…) crosses it within ~3 frames. Because v_min scales with σ, the
same constants work near and far from the camera (spec §3).

## 6. Gesture hysteresis (state machine level)

For threshold-based conditions (e.g. pinch distance `d_pinch`):

```
enter_active:  d < d_on    (d_on  = μ + k_on·σ)
exit_active:   d > d_off   (d_off = μ + k_off·σ,  k_off > k_on)
```

plus temporal confirmation: `n_on` consecutive frames to enter, `n_off` to exit
(start 3 / 5). This kills PINCH/NO_PINCH flicker at the boundary (spec §6).

## 7. Anchoring (no jumps at gesture boundaries)

On activation: `anchor = (hand_filtered, object_state)`. During active:
`delta = hand - anchor_hand` → mapped to object. On release: object stays; next
activation takes a **new** anchor. Combined with dead zone this yields: stop hand
⇒ object stops; tremble ⇒ nothing; release ⇒ frozen; re-grab ⇒ no jump.

## 8. Camera motion compensation — deferred (D8)

Phase 1–8 assume static camera. Normalizing by hand bounding-box size already
removes distance drift effects on thresholds. If testing shows background motion
noise, add sparse optical-flow background compensation **as a separate stage
between tracker and filter**, measured before/after via the debug overlay.

## 9. How we'll know it works (Phase 2 exit criteria)

- Hand still 30 s: object rotation delta ≤ 0.5° peak-to-peak.
- Deliberate 90° rotation: reaches ≥ 80° within 0.5 s of motion start (responsiveness).
- No outlier sample ever visibly moves the object (MAD gate working).
