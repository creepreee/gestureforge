"""Message schema for vision ↔ Blender IPC (D4 — single source of truth).

Transport: UDP datagrams on localhost, one JSON object per datagram.
Rules (DECISIONS D4):
- newest-wins: every message carries a monotonically increasing `seq`;
  receivers drop anything with `seq <= last_seen`
- every message carries `t_send` (ms, sender clock) for latency telemetry
- schema version field `v`; receivers reject unknown versions

Message types (v1):
- hello:    vision process announced itself (add-on shows connection status)
- pose:     per-frame interaction command (rotate/scale/translate deltas)
- gesture:  gesture state notice (diagnostics; not needed for control)
- bye:      vision process shutting down

Design: the add-on stays dumb (ARCHITECTURE invariant 4) — `pose` carries
already-computed deltas, not raw landmarks. All math lives in the vision
process.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Optional, Tuple

SCHEMA_VERSION = 1

# Message type constants (string discriminators on the wire).
HELLO = "hello"
POSE = "pose"
GESTURE = "gesture"
BYE = "bye"

KNOWN_TYPES = (HELLO, POSE, GESTURE, BYE)


class ProtocolError(ValueError):
    """Raised for malformed or unknown-version messages."""


@dataclass
class Message:
    """Base envelope; every message on the wire carries these fields."""

    type: str
    seq: int
    t_send: int                    # sender clock, ms
    v: int = SCHEMA_VERSION
    payload: Dict[str, Any] = field(default_factory=dict)

    def to_json(self) -> bytes:
        return json.dumps(asdict(self), separators=(",", ":")).encode("utf-8")


def encode(msg_type: str, seq: int, t_send_ms: int,
           **payload: Any) -> bytes:
    """Build and serialize one message; validates the type up front."""
    if msg_type not in KNOWN_TYPES:
        raise ProtocolError(f"unknown message type: {msg_type!r}")
    return Message(type=msg_type, seq=seq, t_send=t_send_ms,
                   payload=payload).to_json()


def decode(data: bytes) -> Message:
    """Parse one datagram into a Message; raises ProtocolError if invalid."""
    try:
        obj = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ProtocolError(f"not valid JSON: {exc}") from exc
    if not isinstance(obj, dict):
        raise ProtocolError("message must be a JSON object")
    for key in ("type", "seq", "t_send", "v"):
        if key not in obj:
            raise ProtocolError(f"missing required field: {key!r}")
    if obj["v"] != SCHEMA_VERSION:
        raise ProtocolError(f"unsupported schema version: {obj['v']!r}")
    if obj["type"] not in KNOWN_TYPES:
        raise ProtocolError(f"unknown message type: {obj['type']!r}")
    if not isinstance(obj["seq"], int) or not isinstance(obj["t_send"], int):
        raise ProtocolError("'seq' and 't_send' must be integers")
    payload = obj.get("payload", {})
    if not isinstance(payload, dict):
        raise ProtocolError("'payload' must be an object")
    return Message(
        type=obj["type"], seq=obj["seq"], t_send=obj["t_send"],
        v=obj["v"], payload=payload,
    )


def make_pose(seq: int, t_send_ms: int,
              rotate: Optional[Tuple[float, float, float]] = None,
              scale: Optional[float] = None,
              translate: Optional[Tuple[float, float, float]] = None,
              confidence: str = "NONE") -> bytes:
    """One per-frame interaction command (all deltas optional, all-relative).

    - rotate:    (rx, ry, rz) world-space Euler delta, radians
    - scale:     multiplicative factor (1.0 = no change)
    - translate: (dx, dy, dz) world-space offset

    Numeric inputs are coerced to Python floats — callers hand over numpy
    scalars from landmark math (float32), which json.dumps rejects.
    """

    def _floats(v):
        return [float(x) for x in v] if v is not None else None

    return encode(
        POSE, seq, t_send_ms,
        rotate=_floats(rotate),
        scale=float(scale) if scale is not None else None,
        translate=_floats(translate),
        confidence=confidence,
    )


def make_hello(seq: int, t_send_ms: int, sender: str = "vision") -> bytes:
    return encode(HELLO, seq, t_send_ms, sender=sender)


def make_gesture(seq: int, t_send_ms: int,
                 name: str, event: str, handedness: str) -> bytes:
    return encode(GESTURE, seq, t_send_ms, name=name, event=event,
                  handedness=handedness)


def make_bye(seq: int, t_send_ms: int) -> bytes:
    return encode(BYE, seq, t_send_ms)