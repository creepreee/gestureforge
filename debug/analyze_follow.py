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


def per_frame_deltas(x: np.ndarray) -> np.ndarray:
    """Per-frame landmark displacement (n-1, 21) — drift-invariant jitter."""
    return np.linalg.norm(np.diff(x, axis=0), axis=2)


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
        # Frames where the raw pair is nearly coincident in projection (e.g.
        # a folded finger seen end-on: raw DIP≈TIP) explode the ratio for
        # even a tiny filtered offset — a metric artifact, not deformation.
        # Only count pairs whose raw length is > 5% of that pair's
        # track-median length.
        ratios = []
        for a, b in ADJACENT_PAIRS:
            len_raw = np.linalg.norm(raw[:, a] - raw[:, b], axis=1)
            len_fil = np.linalg.norm(fil[:, a] - fil[:, b], axis=1)
            med = np.median(len_raw)
            ok = len_raw > 0.05 * max(med, 1e-9)
            ratios.append(np.where(ok, len_fil / np.maximum(len_raw, 1e-9), 1.0))
        ratios = np.stack(ratios)  # (pairs, n)
        dev = np.abs(ratios - 1.0)
        print(f"  deformation (filtered/raw pair length, well-defined pairs): "
              f"p95 dev {np.percentile(dev, 95) * 100:.1f}%, "
              f"max dev {dev.max() * 100:.1f}%")

        # Divergence events: consecutive frames where the worst landmark
        # error exceeds 0.1 view units (~10% of a hand). Split by whether the
        # filter had control: at LOW/NONE confidence the output is frozen by
        # design (D9 HOLD), so any divergence there is tracker degradation
        # (e.g. mirrored re-detection near the frame edge), not filter lag.
        worst = d.max(axis=1)                      # (n,)
        conf_arr = np.array(t["conf"])
        controlled = np.isin(conf_arr, ["HIGH", "MEDIUM"])

        def events(mask):
            ev, run = [], []
            for e, ok in zip(worst, mask):
                if ok and e > 0.100:
                    run.append(e)
                elif run:
                    ev.append(run)
                    run = []
            if run:
                ev.append(run)
            return ev

        ev_all = events(np.ones(n, dtype=bool))
        ev_ctrl = events(controlled)
        print(f"  divergence events (worst err > 0.1): "
              f"{len(ev_ctrl)} while filter had control "
              f"({100 * len(ev_ctrl) / max(n, 1):.0f}% of track time), "
              f"{len(ev_all)} total (rest = LOW-confidence HOLD)")
        if ev_ctrl:
            lens = [len(e) for e in ev_ctrl]
            peaks = [max(e) for e in ev_ctrl]
            print(f"    controlled events: max duration {max(lens)} frames, "
                  f"max peak {max(peaks) * 1000:.0f} (x1000)")

        # Jitter suppression while still: per-frame deltas are drift-invariant
        # (positional std conflates slow drift with per-frame noise).
        m = still_mask(raw[:, 0, :])[1:]  # align with delta arrays
        if m.sum() >= 10:
            rd = per_frame_deltas(raw)
            fd = per_frame_deltas(fil)
            raw_j = rd[m].mean()
            fil_j = fd[m].mean()
            print(f"  still frames {m.sum()}: per-frame jitter "
                  f"raw {raw_j * 1000:.2f} -> filtered {fil_j * 1000:.2f} "
                  f"({(1 - fil_j / raw_j) * 100:.0f}% suppressed)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())