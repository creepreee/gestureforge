"""Gesture state machine + engine (Phase 3, DECISIONS D7).

Per-gesture hysteresis machine (JITTER_DESIGN §6):

    IDLE ──activation n_on frames──▶ PENDING ──n_on total──▶ ACTIVE
      ▲                                                       │
      └────────────── release n_off frames ◀──────────────────┘
                        (RELEASING in between)

Temporal confirmation (min_confirm_frames to enter, min_release_frames to
exit) + threshold hysteresis in the gesture conditions kill flicker at
gesture boundaries. Degraded tracking (frame confidence < MEDIUM) HOLDS the
machine silently (invariant 5); a frame with no hands releases any gesture
in progress immediately.

Events emitted: activated / updated / released, each with the payload from
the gesture's `update` (Phase 4 uses the activation payload as the anchor).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, List, Optional

from gestures.definitions import Gesture, GestureContext, create_default_gestures
from vision.frame import Confidence, Frame


class GestureState(Enum):
    IDLE = "IDLE"
    PENDING = "PENDING"
    ACTIVE = "ACTIVE"
    RELEASING = "RELEASING"


@dataclass
class GestureEvent:
    """One state-machine transition or ACTIVE-frame update."""

    gesture: str
    event: str                 # "activated" | "updated" | "released"
    handedness: str
    timestamp_ms: int
    payload: Any = None


class GestureStateMachine:
    """Hysteresis + temporal confirmation for a single gesture (D7)."""

    def __init__(self, gesture: Gesture):
        self.gesture = gesture
        self.state = GestureState.IDLE
        self._count = 0
        self._handedness = ""

    def step(self, ctx: GestureContext) -> List[GestureEvent]:
        events: List[GestureEvent] = []
        s = self.state

        if s is GestureState.IDLE:
            if self.gesture.activation(ctx):
                self.state = GestureState.PENDING
                self._count = 1
                self._handedness = self._primary_name(ctx)

        elif s is GestureState.PENDING:
            if self.gesture.activation(ctx):
                self._count += 1
                if self._count >= self.gesture.min_confirm_frames:
                    self.state = GestureState.ACTIVE
                    self._count = 0
                    events.append(self._event(
                        "activated", ctx,
                        payload=self.gesture.update(ctx),
                    ))
            else:
                self.state = GestureState.IDLE
                self._count = 0

        elif s is GestureState.ACTIVE:
            events.append(self._event(
                "updated", ctx, payload=self.gesture.update(ctx),
            ))
            if self.gesture.release(ctx):
                self.state = GestureState.RELEASING
                self._count = 1

        elif s is GestureState.RELEASING:
            if self.gesture.release(ctx):
                self._count += 1
                if self._count >= self.gesture.min_release_frames:
                    self.state = GestureState.IDLE
                    self._count = 0
                    events.append(self._event("released", ctx))
            else:
                # release flickered: back to ACTIVE, keep updating
                self.state = GestureState.ACTIVE
                self._count = 0

        return events

    def force_release(self, ctx: GestureContext) -> Optional[GestureEvent]:
        """Hand left the frame: emit a release if a gesture was in progress."""
        if self.state is GestureState.IDLE:
            return None
        ev = self._event("released", ctx)
        self.state = GestureState.IDLE
        self._count = 0
        return ev

    def _primary_name(self, ctx: GestureContext) -> str:
        hc = ctx.primary_hand()
        return hc[0].handedness if hc else ""

    def _event(self, kind: str, ctx: GestureContext,
               payload: Any = None) -> GestureEvent:
        return GestureEvent(
            gesture=self.gesture.name,
            event=kind,
            handedness=self._handedness or self._primary_name(ctx),
            timestamp_ms=ctx.timestamp_ms,
            payload=payload,
        )


class GestureEngine:
    """Evaluates every registered gesture once per frame."""

    def __init__(self, gestures: Optional[List[Gesture]] = None):
        self.gestures = gestures if gestures is not None else create_default_gestures()
        self._machines = {
            g.name: GestureStateMachine(g) for g in self.gestures
        }

    @property
    def states(self) -> dict:
        """name → GestureState, for the debug HUD (gesture notice)."""
        return {name: m.state for name, m in self._machines.items()}

    def update(self, frame: Frame,
               hand_levels: Optional[List[Confidence]] = None) -> List[GestureEvent]:
        """Evaluate all gestures for one frame; returns emitted events."""
        hands = frame.filtered_hands or []
        levels = list(hand_levels) if hand_levels else [Confidence.HIGH] * len(hands)
        ctx = GestureContext(
            hands=hands,
            hand_levels=levels,
            frame_confidence=frame.confidence,
            timestamp_ms=frame.timestamp_ms,
        )

        # No hands at all: any gesture in progress ends now (the user put the
        # hand down; a release is not a tracking-quality judgment).
        if not ctx.hands:
            events = []
            for machine in self._machines.values():
                ev = machine.force_release(ctx)
                if ev is not None:
                    events.append(ev)
            return events

        # Degraded tracking → HOLD: keep current state, emit nothing
        # (invariant 5 — downstream stages freeze on LOW/NONE anyway).
        if ctx.frame_confidence < Confidence.MEDIUM:
            return []

        events: List[GestureEvent] = []
        for machine in self._machines.values():
            events.extend(machine.step(ctx))
        return events