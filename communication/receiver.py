"""Reference UDP receiver (D4): newest-wins datagram consumption.

Python reference implementation of the receiver logic the Blender add-on
mirrors (stdlib-only there): bind, poll, drop out-of-order packets. Used by
integration tests; the add-on re-implements the ~30 lines in Blender's
modal operator.
"""

from __future__ import annotations

import socket
from typing import Optional, Tuple

from communication import protocol
from communication.protocol import Message, ProtocolError


class UdpReceiver:
    """Binds a UDP port; `poll()` returns the newest valid in-order message."""

    def __init__(self, host: str = "127.0.0.1", port: int = 9870):
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind((host, port))
        self._sock.setblocking(False)
        self.last_seq: int = -1
        self.dropped_out_of_order: int = 0
        self.dropped_invalid: int = 0

    def poll(self) -> Optional[Message]:
        """Drain the socket; return the newest valid in-order message.

        Newest-wins (D4): multiple queued datagrams collapse to the one
        with the highest seq; anything <= the highest seq seen (including
        earlier in this same drain) is stale and dropped.
        """
        newest: Optional[Message] = None
        high = self.last_seq
        while True:
            try:
                data, _addr = self._sock.recvfrom(65536)
            except BlockingIOError:
                break
            try:
                msg = protocol.decode(data)
            except ProtocolError:
                self.dropped_invalid += 1
                continue
            if msg.seq <= high:
                self.dropped_out_of_order += 1
                continue
            high = msg.seq
            newest = msg
        if newest is not None:
            self.last_seq = high
        return newest

    def close(self) -> None:
        self._sock.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()