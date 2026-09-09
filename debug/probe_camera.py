"""Camera probe: enumerate supported resolution/FPS modes (T1.2).

Logs actual driver-accepted settings via CAP_PROP_DSHOW (DirectShow backend on
Windows exposes real negotiated values; MSMF often reports wrong caps).
Run:  python -m debug.probe_camera
"""

from __future__ import annotations

import cv2

CANDIDATES = [
    (1280, 720, 30),
    (1280, 720, 60),
    (1920, 1080, 30),
    (2560, 1440, 30),
    (640, 480, 30),
    (640, 480, 60),
    (640, 360, 30),
    (320, 240, 30),
]


def probe(camera_index: int = 0) -> None:
    cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        print(f"camera {camera_index}: could not open")
        return

    print(f"camera {camera_index}: opened (CAP_DSHOW)")
    print(f"{'requested':>16} {'negotiated':>16}  ok")
    for w, h, fps in CANDIDATES:
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
        cap.set(cv2.CAP_PROP_FPS, fps)
        got_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        got_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        got_fps = cap.get(cv2.CAP_PROP_FPS)
        ok = got_w == w and got_h == h
        print(f"{w}x{h}@{fps:>2} {got_w}x{got_h}@{got_fps:>5.1f}  {'YES' if ok else 'no'}")

    # Smoke-read: verify frames actually arrive at the negotiated mode.
    import time
    n, t0 = 0, time.perf_counter()
    while time.perf_counter() - t0 < 1.0:
        ok, _ = cap.read()
        if not ok:
            break
        n += 1
    print(f"smoke read: {n} frames in 1.0 s")

    cap.release()


if __name__ == "__main__":
    import sys
    idx = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    probe(idx)
