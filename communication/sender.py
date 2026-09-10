"""Vision-side UDP sender (D4): fire-and-forget JSON datagrams.

- one datagram per frame at most (pose), plus event messages (hello, bye,
  gesture transitions)
- monotonically increasing `seq`; the receiver drops out-of-order packets
- send failures never crash the vision loop (UDP on localhost is
  best-effort by design; Blender being closed must not stop tracking)
"""

from __future__ import annotations

import socket
import time
from typing import Optional, Tuple

from communication import protocol
from config import settings


class VisionSender:
    """Sends interaction commands to the Blender add-on over UDP."""

    def __init__(self, host: str = None, port: int = None):
        self.host = host or settings.UDP_SEND_IP
        self.port = port or settings.UDP_SEND_PORT
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        # Seed seq from the wall clock: the receiver's newest-wins filter
        # remembers the highest seq it has seen, so a restarted process
        # must never count backwards (found live 2026-09-09: every packet
        # of every run after the first was dropped as stale). ms timestamp
        # guarantees monotonic increase across restarts.
        self._seq = int(time.time() * 1000) & 0x3FFFFFFF
        self.enabled = True

    @property
    def seq(self) -> int:
        return self._seq

    def _next_seq(self) -> int:
        self._seq += 1
        return self._seq

    def _t_send(self) -> int:
        return int(time.perf_counter() * 1000) & 0x7FFFFFFF

    def _send(self, data: bytes) -> None:
        if not self.enabled:
            return
        try:
            self._sock.sendto(data, (self.host, self.port))
        except OSError:
            # localhost UDP send failures are transient (buffer full, network
            # stack hiccups); dropping a frame is always preferable to
            # crashing the vision loop
            pass

    def hello(self) -> None:
        self._send(protocol.make_hello(self._next_seq(), self._t_send()))

    def bye(self) -> None:
        self._send(protocol.make_bye(self._next_seq(), self._t_send()))

    def pose(self,
             rotate: Optional[Tuple[float, float, float]] = None,
             scale: Optional[float] = None,
             translate: Optional[Tuple[float, float, float]] = None,
             confidence: str = "NONE") -> None:
        self._send(protocol.make_pose(
            self._next_seq(), self._t_send(),
            rotate=rotate, scale=scale, translate=translate,
            confidence=confidence,
        ))

    def gesture(self, name: str, event: str, handedness: str) -> None:
        self._send(protocol.make_gesture(
            self._next_seq(), self._t_send(),
            name=name, event=event, handedness=handedness,
        ))

    def close(self) -> None:
        try:
            self.bye()
        finally:
            self._sock.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()