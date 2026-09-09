"""Diagnose hand-detection failure (2026-09-08).

The live pipeline passes OpenCV BGR frames to mediapipe labeled as SRGB
without converting — a suspected red/blue swap that degrades detection
confidence. This script runs the model on identical frames under several
configurations and reports which find a hand:

  - color order: RGB (correct) vs BGR (current pipeline behavior)
  - flip on/off
  - detection confidence 0.5 (current) / 0.2

If RGB finds the hand where BGR does not, the color bug is confirmed.

Run:  python -m debug.diagnose_detection --duration 15
"""

from __future__ import annotations

import argparse
import time

import cv2

from config import settings


def build_landmarkers():
    """One HandLandmarker (IMAGE mode) per config under test."""
    import mediapipe as mp
    from mediapipe.tasks.python import vision
    from mediapipe.tasks.python.core.base_options import BaseOptions

    base = BaseOptions(model_asset_path=str(settings.MODEL_PATH))

    # (label, color_order, flip, detection_confidence)
    specs = [
        ("BGR  flip on  0.5 (current pipeline)", "bgr", True, 0.5),
        ("RGB  flip on  0.5", "rgb", True, 0.5),
        ("RGB  flip on  0.2", "rgb", True, 0.2),
        ("RGB  flip off 0.5", "rgb", False, 0.5),
        ("BGR  flip off 0.5", "bgr", False, 0.5),
    ]
    configs = []
    for label, color, flip, det_conf in specs:
        opts = vision.HandLandmarkerOptions(
            base_options=base,
            running_mode=vision.RunningMode.IMAGE,
            num_hands=settings.NUM_HANDS,
            min_hand_detection_confidence=det_conf,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        configs.append((label, color, flip, vision.HandLandmarker.create_from_options(opts)))
    return configs


def main() -> int:
    parser = argparse.ArgumentParser(description="Hand-detection diagnostic")
    parser.add_argument("--duration", type=float, default=15.0)
    parser.add_argument("--camera", type=int, default=settings.CAMERA_INDEX)
    args = parser.parse_args()

    cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, settings.CAMERA_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, settings.CAMERA_HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, settings.CAMERA_FPS)
    if not cap.isOpened():
        print("could not open camera")
        return 1

    import mediapipe as mp
    configs = build_landmarkers()
    print("model instances:", len(configs))
    print("Sit as you were. Show your RIGHT hand open, palm to camera, at")
    print("the same distance as before — face + hand in frame. Go!")

    import os
    import pathlib

    counts = {label: 0 for label, _, _, _ in configs}
    total = 0
    frames_dir = pathlib.Path(__file__).resolve().parent / "frames"
    frames_dir.mkdir(exist_ok=True)
    start = time.perf_counter()
    last_save = 0.0
    while time.perf_counter() - start < args.duration:
        ok, bgr = cap.read()
        if not ok:
            continue
        total += 1
        # Save one raw frame per second for later inspection.
        now = time.perf_counter()
        if now - last_save >= 1.0:
            last_save = now
            cv2.imwrite(str(frames_dir / f"diag_{total:04d}.png"), bgr)
        for label, color, flip, lm in configs:
            img = cv2.flip(bgr, 1) if flip else bgr
            if color == "rgb":
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=img)
            res = lm.detect(mp_img)
            if res.hand_landmarks:
                counts[label] += 1
    cap.release()
    for _, _, _, lm in configs:
        lm.close()

    print(f"\n{total} frames analyzed")
    for label, c in counts.items():
        print(f"{label:<32} {c:>6}/{total} ({100.0 * c / max(total, 1):5.1f}%)")

    # Channel-order check on the saved frames: skin in true RGB has R>G>B;
    # if the model receives BGR data labeled SRGB, skin appears as B>G>R.
    n_skin_rgb = n_skin_bgr = 0
    saved = sorted(frames_dir.glob("diag_*.png"))
    for p in saved:
        bgr = cv2.imread(str(p))
        if bgr is None:
            continue
        b, g, r = bgr[..., 0].astype(int), bgr[..., 1].astype(int), bgr[..., 2].astype(int)
        bright = r + g + b > 450  # skin-typical brightness band
        n_skin_rgb += int((bright & (r > g) & (g > b) & (r - b > 15)).sum())
        n_skin_bgr += int((bright & (b > g) & (g > r) & (b - r > 15)).sum())
    print(f"\nsaved frames: {len(saved)} ({frames_dir})")
    print(f"skin-like pixels in true-RGB order (R>G>B): {n_skin_rgb}")
    print(f"skin-like pixels under BGR-swap (B>G>R):    {n_skin_bgr}")
    if n_skin_rgb > n_skin_bgr:
        print(">> frames ARE proper RGB -> color swap is NOT the cause")
    else:
        print(">> frames look BGR-swapped -> model is seeing wrong colors")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())