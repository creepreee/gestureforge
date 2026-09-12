"""Vision process entry point (Phase 2).

Wires camera → HandTracker → landmark processing (inside tracker) →
confidence → filtering → telemetry → visualizer. Run:

    python -m vision.main
"""

from __future__ import annotations

import argparse
import time

from config import settings
from communication.sender import VisionSender
from debug.landmark_log import LandmarkLog
from debug.telemetry import Telemetry
from debug.visualizer import Visualizer
from gestures.gesture_engine import GestureEngine, GestureState
from interaction.rotation_controller import RotationController
from vision import confidence as confidence_mod
from vision.filters import HandFilter
from vision.hand_tracker import HandTracker


def parse_args():
    parser = argparse.ArgumentParser(description="GestureForge vision process")
    parser.add_argument("--camera", type=int, default=settings.CAMERA_INDEX)
    parser.add_argument("--no-window", action="store_true",
                        help="disable the debug overlay window")
    parser.add_argument("--no-telemetry", action="store_true",
                        help="disable CSV telemetry logging")
    parser.add_argument("--duration", type=float, default=0.0,
                        help="stop after N seconds (0 = run until 'q')")
    parser.add_argument("--record-landmarks", type=str, default=None,
                        metavar="CSV",
                        help="record raw + filtered landmarks per frame for "
                             "raw-vs-filtered follow analysis")
    parser.add_argument("--no-udp", action="store_true",
                        help="disable sending pose messages to Blender")
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    telemetry = None if args.no_telemetry else Telemetry("telemetry_phase2.csv")
    landmark_log = (
        LandmarkLog(args.record_landmarks) if args.record_landmarks else None
    )
    visualizer = Visualizer(show=not args.no_window)
    hand_filter = HandFilter()
    gesture_engine = GestureEngine()
    rotation = RotationController()
    sender = None if args.no_udp else VisionSender()
    if sender:
        sender.hello()

    frames_processed = 0
    start = time.perf_counter()
    last_timestamp_ms = None

    try:
        with HandTracker(camera_index=args.camera) as tracker:
            print(
                f"camera {tracker.frame_width}x{tracker.frame_height} — "
                f"model: {settings.MODEL_PATH}"
            )
            running = True
            while running:
                # Checked before the frame so a no-frame stall (e.g. camera
                # hiccup) can't extend a --duration run forever (2026-09-08).
                if args.duration and (
                    time.perf_counter() - start >= args.duration
                ):
                    running = False
                    break

                t0 = time.perf_counter()
                bgr = tracker.read_bgr()
                capture_ms = (time.perf_counter() - t0) * 1000
                if bgr is None:
                    continue

                t1 = time.perf_counter()
                result = tracker.process_frame(bgr)
                detect_ms = (time.perf_counter() - t1) * 1000
                if result is None:  # late frame, dropped
                    continue
                frame, display_bgr = result

                t2 = time.perf_counter()
                hand_confs = [
                    confidence_mod.hand_confidence(
                        h.visibility,
                        landmarks_view=h.landmarks,
                        handedness_score=h.score,
                    )
                    for h in frame.hands
                ]
                frame.confidence = confidence_mod.frame_confidence(hand_confs)

                # Confidence is derived from RAW landmarks (the filter has not
                # run yet this frame) — documented pipeline order (T2.6).
                dt = (
                    (frame.timestamp_ms - last_timestamp_ms) / 1000.0
                    if last_timestamp_ms is not None
                    else 1.0 / settings.DEFAULT_FPS
                )
                frame.filtered_hands = hand_filter.update(
                    frame.hands,
                    dt=dt,
                    confidences=[c.level for c in hand_confs],
                    timestamp_ms=frame.timestamp_ms,
                )
                last_timestamp_ms = frame.timestamp_ms

                # Phase 3: gesture engine consumes FILTERED hands + confidence
                # (ARCHITECTURE invariant 2). Events drive interaction in
                # Phase 4; the HUD shows the live state below.
                events = gesture_engine.update(
                    frame, [c.level for c in hand_confs]
                )

                # Phase 4: FIST anchors and rotates (D6 arcball hybrid).
                # Rotation deltas + gesture notices go to Blender over UDP.
                for ev in events:
                    if sender and ev.event in ("activated", "released"):
                        sender.gesture(ev.gesture, ev.event, ev.handedness)
                states = gesture_engine.states
                # Control uses RAW landmarks, not filtered ones (live finding
                # 2026-09-12): the filter's smoothing time constant adds visible
                # lag + jitter-induced stop-go motion to object control. Blender
                # integrates the per-frame deltas itself, which averages out
                # landmark noise — the filter stays for the HUD skeleton only.
                # RAW is still dead-zone-gated and clamped in the controller.
                ctrl_hand = frame.hands[0] if frame.hands else None
                if states.get("FIST") == GestureState.ACTIVE and ctrl_hand is not None:
                    if not rotation.active:
                        rotation.start(ctrl_hand)
                    rx, ry, rz = rotation.update(ctrl_hand)
                    if sender:
                        sender.pose(rotate=(rx, ry, rz),
                                    confidence=frame.confidence.name)
                else:
                    rotation.stop()
                if landmark_log:
                    landmark_log.write_frame(frame)
                process_ms = (time.perf_counter() - t2) * 1000

                fps = telemetry.tick_fps() if telemetry else 0.0
                if telemetry:
                    telemetry.log_frame(
                        seq=frame.seq,
                        timestamp_ms=frame.timestamp_ms,
                        capture_ms=capture_ms,
                        detect_ms=detect_ms,
                        process_ms=process_ms,
                        num_hands=len(frame.hands),
                        confidence=frame.confidence.name,
                        dropped_late_frames=tracker._dropped_late_frames,
                    )

                canvas = visualizer.draw(
                    display_bgr, frame, fps, capture_ms, detect_ms,
                    show_filtered=visualizer.show_filtered,
                    gestures=gesture_engine.states,
                )
                running = visualizer.show_frame(canvas)
                frames_processed += 1
    finally:
        elapsed = time.perf_counter() - start
        if telemetry:
            telemetry.close()
        if landmark_log:
            landmark_log.close()
        if sender:
            sender.close()
        visualizer.close()
        if frames_processed:
            print(
                f"{frames_processed} frames in {elapsed:.1f}s "
                f"= {frames_processed / elapsed:.1f} FPS avg"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
