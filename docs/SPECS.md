# System Specifications (verified on this machine, 2026-09-07)

## Hardware

| Item | Value | Source |
|---|---|---|
| Camera | ACER QHD User Facing (integrated webcam, present & OK) | Windows PnP device query |
| Resolution target | 1280×720 @ 30 FPS (QHD sensor; we run reduced for FPS headroom) | project decision |
| OS | Windows (bash/Git Bash shell) | environment |

Camera specs to be confirmed empirically in Phase 1 (task T1.2): actual max
resolution/FPS via OpenCV probe. Do not assume QHD native output.

## Software versions (verified)

| Component | Version | Verification |
|---|---|---|
| Blender (portable) | 4.5.9 | `blender.exe` found at `C:/users/ubaid_i2c/Downloads/blender-4.5.9-windows-x64/blender-4.5.9-windows-x64/` |
| Blender bundled Python | 3.11 (`python311.dll`, `4.5/python/`) | on-disk inspection |
| App Python (vision side) | 3.10.19 (miniconda, `C:/users/ubaid_i2c/miniconda3`) | `python --version` |
| Other Pythons present | 3.14 (`py -3.14`), Python310 install | `py -0p` — **do not use 3.14: no mediapipe wheels** |
| pip | 26.0.1 | `pip --version` |
| numpy (already installed) | 2.2.6 | `pip list` |
| mediapipe (to install) | 1.0.1 — wheels for Python 3.9–3.12 only | PyPI (Aug 2026 release) |
| opencv-python (to install) | latest 4.x | for capture + debug drawing |
| Blender add-on runtime deps | **none beyond stdlib** (`socket`, `json`) | by design (DECISIONS D3/D4) |

## What the system includes (scope)

In scope (Phases 1–10):
1. Real-time 2-hand tracking (21 landmarks/hand, 3D + visibility)
2. Filtering/stabilization pipeline (One Euro, dead zone, outlier rejection)
3. Declarative gesture definitions + hysteresis state machine
4. Interaction modes: ROTATE, SCALE, TRANSLATE, SELECT, INSPECT
5. Relative-delta anchored manipulation; arcball-style rotation
6. Two-hand relative scaling with min/max clamp
7. UDP JSON IPC to Blender; Blender 4.5 add-on receiver + object controller
8. Calibration procedure (neutral pose, range, noise σ estimation)
9. Debug UI overlay (raw vs filtered, confidence, velocity, gesture state)
10. Telemetry + FPS/latency measurement

Out of scope for now (post-Phase-10 / future):
Holographic UI overlays, hand trails, radial menus, multi-object hierarchies,
timeline/material/lighting control, camera control, simulation controls.

## Performance targets

| Metric | Target |
|---|---|
| Vision loop FPS | ≥ 30 on CPU |
| End-to-end latency (camera→Blender apply) | ≤ 100 ms |
| Blender handler cost | ≤ 1 ms/frame (depsgraph-free, object matrix only) |
| Jitter while hand still | imperceptible (dead zone + One Euro) |

## Coordinate conventions

- MediaPipe: normalized [0,1] image coords, x right, y **down**; z relative depth.
- We convert to a Y-up right-handed view space: `x' = x*2-1`, `y' = (1-y)*2-1` (i.e., y flipped), z scaled by frame width/aspect.
- Blender side: deltas applied as world-space rotations on the target object; mapping constants in `config/settings.py`.
