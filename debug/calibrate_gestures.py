"""Gesture threshold calibration from a recorded landmark CSV (2026-09-09).

Reads a CSV written by `python -m vision.main --record-landmarks ...` and
reports, per frame, the same signals the gesture conditions use —
`pinch_distance` and `extended_finger_count` — grouped into still segments so
thresholds can be set from measured pose distributions instead of guesses.

Usage:
    python -m debug.calibrate_gestures landmarks.csv [start_seq end_seq ...]
"""

from __future__ import annotations

import csv
import sys
from collections import defaultdict

import numpy as np

from gestures.definitions import pinch_distance, extended_finger_count
from vision.frame import Confidence, HandFrame


def load(csv_path: str):
    """Return {handedness: [(seq, HandFrame), ...]} sorted by seq."""
    rows = list(csv.DictReader(open(csv_path)))
    tracks = defaultdict(list)
    for r in rows:
        lm = np.empty((21, 3), dtype=np.float32)
        for i in range(21):
            lm[i] = (float(r[f"rx_{i}"]), float(r[f"ry_{i}"]), float(r[f"rz_{i}"]))
        hand = HandFrame(
            landmarks=lm,
            visibility=np.full(21, np.nan, dtype=np.float32),
            hand_scale=1.0,   # not in the CSV; pinch_distance divides by it
            handedness=r["handedness"],
            score=1.0,
        )
        # scale is needed for normalized pinch: recompute from landmarks
        # exactly like landmark_processor does (bbox diagonal, xy plane)
        mn, mx = lm[:, :2].min(axis=0), lm[:, :2].max(axis=0)
        hand.hand_scale = max(float(np.linalg.norm(mx - mn)), 1e-6)
        tracks[r["handedness"]].append((int(r["seq"]), hand, r["confidence"]))
    for t in tracks.values():
        t.sort(key=lambda x: x[0])
    return tracks


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    tracks = load(sys.argv[1])
    for name, frames in tracks.items():
        print(f"=== hand: {name} ({len(frames)} frames) ===")
        # group into segments separated by gaps in seq or big wrist jumps
        segs, cur = [], [frames[0]]
        for prev, cur_pair in zip(frames, frames[1:]):
            (s0, h0, _), (s1, h1, _) = prev, cur_pair
            jump = float(np.linalg.norm(h1.landmarks[0, :2] - h0.landmarks[0, :2]))
            if s1 - s0 > 5 or jump > 0.15:
                segs.append(cur)
                cur = []
            cur.append(cur_pair)
        segs.append(cur)

        print(f"  {'seq range':>14}  {'frames':>6}  {'pinch p50':>9} {'p90':>6} "
              f"{'ext p50':>7}  conf")
        for seg in segs:
            if len(seg) < 10:
                continue
            pinches = [pinch_distance(h) for _, h, _ in seg]
            exts = [extended_finger_count(h) for _, h, _ in seg]
            confs = [c for _, _, c in seg]
            main_conf = max(set(confs), key=confs.count)
            print(f"  {seg[0][0]:>6}-{seg[-1][0]:<6}  {len(seg):>6}  "
                  f"{np.percentile(pinches, 50):>9.3f} "
                  f"{np.percentile(pinches, 90):>6.3f} "
                  f"{np.median(exts):>7.1f}  {main_conf}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())