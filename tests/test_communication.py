"""Unit tests for the communication layer (protocol D4 + sender/receiver).

Covers:
- message round-trip (encode → decode) for every type
- rejection of malformed / unknown-version / unknown-type datagrams
- newest-wins receive semantics (stale seq dropped, burst collapses)
- sender → receiver over a real localhost UDP socket (integration)
"""

import time

import pytest

from communication import protocol
from communication.protocol import ProtocolError
from communication.receiver import UdpReceiver
from communication.sender import VisionSender


# ---------------------------------------------------------------- protocol

def test_round_trip_all_types():
    t = 1234
    for data in (
        protocol.make_hello(1, t),
        protocol.make_pose(2, t, rotate=(0.1, -0.2, 0.3), confidence="HIGH"),
        protocol.make_pose(3, t, scale=1.5),
        protocol.make_gesture(4, t, "PINCH", "activated", "Right"),
        protocol.make_bye(5, t),
    ):
        msg = protocol.decode(data)
        assert isinstance(msg, protocol.Message)
        assert msg.v == protocol.SCHEMA_VERSION


def test_pose_accepts_numpy_floats():
    """Regression (2026-09-09): rotation math hands over numpy float32
    scalars from landmark arrays; json.dumps rejects them. make_pose must
    coerce to Python floats."""
    import json
    import numpy as np
    data = protocol.make_pose(
        9, 100,
        rotate=(np.float32(0.1), np.float32(-0.2), np.float32(0.3)),
        scale=np.float32(1.25),
        translate=(np.float32(1.0), np.float32(2.0), np.float32(3.0)),
    )
    obj = json.loads(data)
    assert obj["payload"]["rotate"] == pytest.approx([0.1, -0.2, 0.3], abs=1e-6)
    assert obj["payload"]["scale"] == pytest.approx(1.25, abs=1e-6)
    assert all(isinstance(v, float) for v in obj["payload"]["rotate"])


def test_pose_payload_round_trip():
    data = protocol.make_pose(
        7, 500, rotate=(0.1, 0.2, 0.3), scale=1.25,
        translate=(1.0, -2.0, 0.5), confidence="MEDIUM",
    )
    msg = protocol.decode(data)
    assert msg.type == protocol.POSE
    assert msg.seq == 7
    assert msg.t_send == 500
    assert msg.payload["rotate"] == [0.1, 0.2, 0.3]
    assert msg.payload["scale"] == 1.25
    assert msg.payload["translate"] == [1.0, -2.0, 0.5]
    assert msg.payload["confidence"] == "MEDIUM"


def test_unknown_type_rejected_on_encode_and_decode():
    with pytest.raises(ProtocolError):
        protocol.encode("bogus", 1, 0)
    bad = protocol.Message(type="bogus", seq=1, t_send=0).to_json()
    with pytest.raises(ProtocolError):
        protocol.decode(bad)


def test_malformed_datagrams_rejected():
    with pytest.raises(ProtocolError):
        protocol.decode(b"not json at all")
    with pytest.raises(ProtocolError):
        protocol.decode(b"[1, 2, 3]")           # valid JSON, not an object
    with pytest.raises(ProtocolError):
        protocol.decode(b'{"type": "pose"}')     # missing seq/t_send/v
    with pytest.raises(ProtocolError):
        protocol.decode(
            b'{"type": "pose", "seq": 1, "t_send": 2, "v": 99, "payload": {}}'
        )                                        # future version


# --------------------------------------------------------------- receiver

def test_receiver_drops_stale_and_invalid():
    with UdpReceiver(port=59870) as rx:
        # stale first (seq 0 while last_seq=-1 → 0 is fine, use below-1)
        rx._sock.sendto(b"garbage", ("127.0.0.1", 59870))
        rx._sock.sendto(protocol.make_pose(0, 1), ("127.0.0.1", 59870))
        rx._sock.sendto(protocol.make_pose(5, 2), ("127.0.0.1", 59870))
        rx._sock.sendto(protocol.make_pose(3, 3), ("127.0.0.1", 59870))  # stale
        rx._sock.sendto(protocol.make_pose(6, 4), ("127.0.0.1", 59870))
        msg = rx.poll()
        assert msg is not None and msg.seq == 6
        assert rx.dropped_invalid == 1
        assert rx.dropped_out_of_order == 1
        assert rx.last_seq == 6


# ----------------------------------------------------------- integration

def test_sender_to_receiver_integration():
    with UdpReceiver(port=59871) as rx:
        with VisionSender(port=59871) as tx:
            tx.hello()
            time.sleep(0.01)          # let the datagrams land
            tx.pose(rotate=(0.01, 0.02, 0.03), confidence="HIGH")
            tx.pose(scale=1.1)
            last_pose_seq = tx.seq
            time.sleep(0.05)
            msg = rx.poll()
        assert msg is not None
        assert msg.type == protocol.POSE
        assert msg.seq == last_pose_seq  # newest pose won, hello dropped
        assert msg.payload["scale"] == 1.1
        assert msg.payload["rotate"] is None