"""Telemetry: FPS + per-stage latency logging to CSV (T1.7).

One row per processed frame:
    seq, timestamp_ms, fps, capture_ms, detect_ms, process_ms, total_ms,
    num_hands, confidence, dropped_late_frames

The CSV is flushed in batches (every FLUSH_EVERY rows, 2026-09-08) — a
per-row flush was a file syscall per frame at 30 FPS. Batched writes keep a
crashed session within ~0.5 s of data. `*.csv` is gitignored.
"""

from __future__ import annotations

import csv
import time
from typing import Optional


class Telemetry:
    """Measures per-stage latency and sustains-FPS accounting."""

    FLUSH_EVERY = 15  # CSV rows between flushes (~0.5 s at 30 FPS)

    def __init__(self, csv_path: Optional[str] = None):
        self.csv_path = csv_path
        self._csv_file = None
        self._csv_writer = None

        self.fps = 0.0
        self._fps_frame_count = 0
        self._fps_window_start = time.perf_counter()
        self._since_flush = 0

        if self.csv_path:
            self._csv_file = open(self.csv_path, "w", newline="")
            self._csv_writer = csv.writer(self._csv_file)
            self._csv_writer.writerow(
                [
                    "seq",
                    "timestamp_ms",
                    "fps",
                    "capture_ms",
                    "detect_ms",
                    "process_ms",
                    "total_ms",
                    "num_hands",
                    "confidence",
                    "dropped_late_frames",
                ]
            )
            self._csv_file.flush()

    def tick_fps(self) -> float:
        """Update the FPS estimate once per processed frame."""
        self._fps_frame_count += 1
        now = time.perf_counter()
        elapsed = now - self._fps_window_start
        if elapsed >= 1.0:
            self.fps = self._fps_frame_count / elapsed
            self._fps_frame_count = 0
            self._fps_window_start = now
        return self.fps

    def log_frame(
        self,
        seq: int,
        timestamp_ms: int,
        capture_ms: float,
        detect_ms: float,
        process_ms: float,
        num_hands: int,
        confidence: str,
        dropped_late_frames: int,
    ) -> None:
        """Append one row with measured stage latencies."""
        if not self._csv_writer:
            return
        total = capture_ms + detect_ms + process_ms
        self._csv_writer.writerow(
            [
                seq,
                timestamp_ms,
                f"{self.fps:.2f}",
                f"{capture_ms:.3f}",
                f"{detect_ms:.3f}",
                f"{process_ms:.3f}",
                f"{total:.3f}",
                num_hands,
                confidence,
                dropped_late_frames,
            ]
        )
        self._since_flush += 1
        if self._since_flush >= self.FLUSH_EVERY:
            self._csv_file.flush()
            self._since_flush = 0

    def close(self) -> None:
        if self._csv_file:
            self._csv_file.flush()
            self._csv_file.close()
            self._csv_file = None
            self._csv_writer = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
