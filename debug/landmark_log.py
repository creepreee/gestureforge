"""Landmark recording for raw-vs-filtered follow analysis (2026-09-09).

Writes one CSV row per tracked hand per frame:

    seq, timestamp_ms, hand_idx, handedness, confidence,
    rx_0, ry_0, rz_0, fx_0, fy_0, fz_0, ... for each of the 21 landmarks

(raw = white skeleton, filtered = yellow skeleton). The CSV is consumed by
`debug/analyze_follow.py` to quantify lag, tracking error and skeleton
deformation. `*.csv` is gitignored.
"""

from __future__ import annotations

import csv
from typing import Optional

from vision.frame import Frame

LANDMARK_COUNT = 21


class LandmarkLog:
    """Batched CSV writer for raw + filtered landmark positions."""

    FLUSH_EVERY = 15

    def __init__(self, csv_path: str):
        self.csv_path = csv_path
        self._csv_file = open(csv_path, "w", newline="")
        self._writer = csv.writer(self._csv_file)
        header = ["seq", "timestamp_ms", "hand_idx", "handedness", "confidence"]
        for i in range(LANDMARK_COUNT):
            header += [f"rx_{i}", f"ry_{i}", f"rz_{i}",
                       f"fx_{i}", f"fy_{i}", f"fz_{i}"]
        self._writer.writerow(header)
        self._csv_file.flush()
        self._since_flush = 0

    def write_frame(self, frame: Frame) -> None:
        """Append one row per hand in the frame (raw vs filtered)."""
        hands = frame.hands or []
        filtered = frame.filtered_hands or []
        for idx, (raw, fil) in enumerate(zip(hands, filtered)):
            row = [
                frame.seq,
                frame.timestamp_ms,
                idx,
                raw.handedness,
                frame.confidence.name,
            ]
            for i in range(LANDMARK_COUNT):
                row += [f"{raw.landmarks[i, 0]:.6f}",
                        f"{raw.landmarks[i, 1]:.6f}",
                        f"{raw.landmarks[i, 2]:.6f}",
                        f"{fil.landmarks[i, 0]:.6f}",
                        f"{fil.landmarks[i, 1]:.6f}",
                        f"{fil.landmarks[i, 2]:.6f}"]
            self._writer.writerow(row)
        self._since_flush += 1
        if self._since_flush >= self.FLUSH_EVERY:
            self._csv_file.flush()
            self._since_flush = 0

    def close(self) -> None:
        if self._csv_file:
            self._csv_file.flush()
            self._csv_file.close()
            self._csv_file = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()