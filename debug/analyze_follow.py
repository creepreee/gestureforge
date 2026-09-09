"""Raw-vs-filtered follow analysis for landmark CSVs (2026-09-09).

Reads a CSV written by `debug/landmark_log.py` (via `python -m vision.main
--record-landmarks ...`) and quantifies how well the filtered (yellow)
skeleton follows the raw (white) one:

- tracking error: mean / p95 / max distance between raw and filtered
  landmarks, split into palm joints vs fingertips
- lag: cross-correlation between raw and filtered wrist position over time
- jitter suppression: raw vs filtered std during still segments
- deformation: filtered adjacent-joint distances vs raw (1.0 = rigid match)

Usage:  python -m debug.analyze_follow landmarks.csv
"""

from __future__ import annotations

import csv
import sys
from collections import defaultdict

import numpy as np

L = 21

# Adjacent joint pairs in the hand graph (index chains + palm spread).
ADJACENT_PAIRS = [
    (0, 1), (1, 2), (2, 3), (3, 4),       # thumb
    (0, 5), (5, 6), (6, 7), (7, 8),       # index
    (0, 9), (9, 10), (10, 11), (11, 12),  # middle
    (0, 13), (13, 14), (14, 15), (15, 16),  # ring
    (0, 17), (17, 18), (18, 19), (19, 20),  # pinky
    (5, 9), (9, 13), (13, 17),            # palm spread
]

PALM_JOINTS = [0, 1, 2, 5, 9, 13, 17]
TIP_JOINTS = [4, 8, 12, 16, 20]


def load(csv_path: str):
    """Return {handedness: {raw: (n,21,3), fil: (n,21,3), conf: [..]}}."""
    tracks: dict = defaultdict(lambda: {"raw": [], "fil": [], "conf": []})
    with open(csv_path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            t = tracks[row["handedness"]]
            raw = np.empty((L, 3))
            fil = np.empty((L, 3))
            for i in range(L):
                raw[i] = (float(row[f"rx_{i}"]), float(row[f"ry_{i}"]),
                          float(row[f"rz_{i}"]))
                fil[i] = (float(row[f"fx_{i}"]), float(row[f"fy_{i}"]),
                          float(row[f"fz_{i}"]))
            t["raw"].append(raw)
            t["fil"].append(fil)
            t["conf"].append(row["confidence"])
    out = {}
    for name, t in tracks.items():
        out[name] = {
            "raw": np.stack(t["raw"]),
            "fil": np.stack(t["fil"]),
            "conf": t["conf"],
        }
    return out


def dist(raw: np.ndarray, fil: np.ndarray) -> np.ndarray:
    """Per-frame per-landmark Euclidean distance (view-space units)."""
    return np.linalg.norm(raw - fil, axis=2)  # (n, 21)


def estimate_lag(raw_wrist_x: np.ndarray, fil_wrist_x: np.ndarray,
                 max_lag: int = 15) -> int:
    """Cross-correlation argmax shift between raw and filtered wrist x.

    Returns the k with the highest correlation; a NEGATIVE k means the
    filtered signal trails the raw (expected for a low-pass). Callers flip
    the sign to report "filtered trails raw by N frames".
    """
    r = raw_wrist_x - raw_wrist_x.mean()
    f = fil_wrist_x - fil_wrist_x.mean()
    if np.std(r) < 1e-9 or np.std(f) < 1e-9:
        return 0
    best_k, best_c = 0, -1.0
    for k in range(-max_lag, max_lag + 1):
        if k < 0:
            c = float(np.corrcoef(r[:k], f[-k:])[0, 1])
        elif k > 0:
            c = float(np.corrcoef(r[k:], f[:-k])[0, 1])
        else:
            c = float(np.corrcoef(r, f)[0, 1])
        if c > best_c:
            best_c, best_k = c, k
    return best_k


def still_mask(raw_wrist: np.ndarray, thr: float = 0.01) -> np.ndarray:
    """Frames where the raw wrist moved < thr per frame (hand ~still)."""
    speed = np.linalg.norm(np.diff(raw_wrist, axis=0), axis=1)
    mask = np.concatenate([[False], speed < thr])
    return mask


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__)
        return 2
    tracks = load(sys.argv[1])
    if not tracks:
        print("no tracked hands in CSV")
        return 1

    for name, t in tracks.items():
        raw, fil = t["raw"], t["fil"]
        n = len(raw)
        d = dist(raw, fil)
        lag = -estimate_lag(raw[:, 0, 0], fil[:, 0, 0])
        low_frac = sum(c == "LOW" for c in t["conf"]) / n
        hold_frac = sum(c in ("LOW", "NONE") for c in t["conf"]) / n

        print(f"=== hand: {name} ({n} frames) ===")
        print(f"  confidence: {low_frac * 100:.0f}% LOW, "
              f"{hold_frac * 100:.0f}% HOLD (frozen output)")
        print(f"  wrist lag (filtered trails raw): {lag:+d} frames")
        for label, joints in (("palm joints ", PALM_JOINTS),
                              ("finger tips ", TIP_JOINTS)):
            dj = d[:, joints]
            print(f"  {label}: mean {dj.mean() * 1000:.1f}  "
                  f"p95 {np.percentile(dj, 95) * 1000:.1f}  "
                  f"max {dj.max() * 1000:.1f}  (x1000 view units)")

        # Deformation: filtered adjacent-pair length vs raw, per frame.
        ratios = []
        for a, b in ADJACENT_PAIRS:
            len_raw = np.linalg.norm(raw[:, a] - raw[:, b], axis=1)
            len_fil = np.linalg.norm(fil[:, a] - fil[:, b], axis=1)
            ratios.append(len_fil / np.maximum(len_raw, 1e-9))
        ratios = np.stack(ratios)  # (pairs, n)
        dev = np.abs(ratios - 1.0)
        print(f"  deformation (filtered/raw pair length): "
              f"p95 dev {np.percentile(dev, 95) * 100:.1f}%, "
              f"max dev {dev.max() * 100:.1f}%")

        # Jitter suppression while still (hand held steady).
        m = still_mask(raw[:, 0, :])
        if m.sum() >= 10:
            raw_std = np.std(raw[m, :, :2], axis=0).mean()
            fil_std = np.std(fil[m, :, :2], axis=0).mean()
            print(f"  still frames {m.sum()}: raw std {raw_std * 1000:.2f} "
                  f"-> filtered std {fil_std * 1000:.2f} "
                  f"({(1 - fil_std / raw_std) * 100:.0f}% suppressed)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())