"""Blender 4.5 add-on: hand-gesture control via UDP (D3/D4, ARCHITECTURE).

Runtime deps: **stdlib only** (socket, json) — no numpy, no vision code.
The add-on is deliberately dumb (invariant 4): it receives already-computed
deltas on the wire and applies them to the target object. All math lives in
the vision process.

Install: Blender → Edit → Preferences → Add-ons → Install… → select this
file's parent as a zip (or copy this folder into Blender's addons dir).
Enable "GestureForge Bridge" in the add-on preferences.

Usage:
  1. Start the vision process (python -m vision.main)
  2. In Blender's 3D view: press N → GestureForge panel → set the target
     object → "Start Listening"
  3. Wave/pinch — the target rotates/scales/translates in real time

Protocol: see communication/protocol.py (single source of truth). The
receiver logic here mirrors communication/receiver.py (newest-wins).
"""

import bpy
import json
import socket

from mathutils import Quaternion, Vector

from bpy.props import (
    BoolProperty,
    FloatProperty,
    IntProperty,
    PointerProperty,
    StringProperty,
)
from bpy.types import Operator, Panel, PropertyGroup

# --- constants mirrored from communication/protocol.py (stdlib-only here;
# keep in sync — the protocol doc is the single source of truth)
SCHEMA_VERSION = 1
TYPE_HELLO = "hello"
TYPE_POSE = "pose"
TYPE_GESTURE = "gesture"
TYPE_BYE = "bye"

DEFAULT_PORT = 9870
MAX_DGRAM = 65536

bl_info = {
    "name": "GestureForge Bridge",
    "author": "GestureForge",
    "version": (0, 1, 0),
    "blender": (4, 5, 0),
    "location": "3D View > Sidebar (N) > GestureForge",
    "description": "Hand-gesture control of objects via UDP from the vision process",
    "category": "System",
}


# ------------------------------------------------------------------ properties

class GestureForgeProperties(PropertyGroup):
    target_object: PointerProperty(
        name="Target",
        type=bpy.types.Object,
        description="Object driven by hand gestures",
    )
    listening: BoolProperty(default=False)
    port: IntProperty(
        name="UDP Port", default=DEFAULT_PORT, min=1024, max=65535,
        description="Port the vision process sends to (settings.UDP_SEND_PORT)",
    )
    apply_rotate: BoolProperty(name="Rotation", default=True)
    apply_scale: BoolProperty(name="Scale", default=True)
    apply_translate: BoolProperty(name="Translation", default=True)
    sensitivity: FloatProperty(
        name="Sensitivity", default=1.0, min=0.1, max=10.0,
        description="Multiplier on received deltas",
    )
    # runtime state (not user-editable)
    last_seq: IntProperty(default=-1)
    vision_connected: BoolProperty(default=False)
    packets_seen: IntProperty(default=0)
    stale_dropped: IntProperty(default=0)


# ------------------------------------------------------- app timer receiver

# Module-level receiver state. A `bpy.app.timers` callback is used instead of
# a modal operator's event timer because **app timers fire even when no
# Blender window has focus** — the user watches the camera overlay while
# gesturing, so a focus-dependent receiver would silently do nothing
# (found in the first live test, 2026-09-09).
_receiver = {
    "sock": None,
}


def _drain_and_apply():
    """App-timer callback: drain the socket, apply the newest message.

    Non-blocking, newest-wins (mirrors communication/receiver.py). Returns
    the next poll interval, or None to stop (unregisters the timer).
    """
    sock = _receiver["sock"]
    if sock is None:
        return None
    props = bpy.context.scene.gestureforge
    newest = None
    high = props.last_seq
    while True:
        try:
            data, _addr = sock.recvfrom(MAX_DGRAM)
        except BlockingIOError:
            break
        except OSError:
            break
        try:
            msg = json.loads(data.decode("utf-8"))
            if msg.get("v") != SCHEMA_VERSION:
                continue
            mtype = msg.get("type")
            seq = msg.get("seq", -1)
        except (UnicodeDecodeError, json.JSONDecodeError, AttributeError):
            continue
        if not isinstance(seq, int) or seq <= high:
            props.stale_dropped += 1
            continue
        high = seq
        newest = msg
    if newest is not None:
        props.last_seq = high
        _apply(props, newest)
    return 1.0 / 60.0


def _view_to_world(v):
    """Convert a view-space rotation VECTOR to world space.

    The wire format carries a rotation vector in the camera view frame
    (x right, y up, z toward the viewer). region_3d.view_rotation maps
    view vectors onto world vectors (it is the viewport orientation;
    view_rotation @ (0,0,-1) is the look direction) — including Blender's
    Z-up convention baked in as a proper rotation, so no mirroring.

    Returns None if no 3D viewport exists (caller falls back to identity).
    """
    wm = bpy.context.window_manager
    for window in wm.windows:
        for area in window.screen.areas:
            if area.type != "VIEW_3D":
                continue
            space = area.spaces.active
            region_3d = getattr(space, "region_3d", None)
            if region_3d is None:
                continue
            return region_3d.view_rotation @ v
    return None


def _apply(props, msg):
    mtype = msg.get("type")
    payload = msg.get("payload", {})

    # Any valid packet is evidence the vision process is alive (the one-shot
    # hello is lost when the add-on binds after vision started).
    props.vision_connected = True

    if mtype == TYPE_HELLO:
        return
    if mtype == TYPE_BYE:
        props.vision_connected = False
        return
    if mtype == TYPE_GESTURE:
        # diagnostics only; the info is visible in the vision HUD
        return
    if mtype != TYPE_POSE:
        return

    obj = props.target_object
    if obj is None:
        return
    props.packets_seen += 1
    k = props.sensitivity

    # Rotation is applied in WORLD space (pre-multiply the object matrix):
    # deltas arrive as a view-space rotation vector and are converted through
    # the live viewport orientation — true trackball semantics. The same hand
    # motion always spins the object the same way on screen, regardless of the
    # object's orientation OR how the viewport is positioned. (Previous bugs,
    # found live 2026-09-11/12: local Euler accumulation was
    # orientation-dependent; ignoring the viewport frame made "hand right"
    # tumble the cube around Blender's depth axis, since the camera looks
    # along world Y by default.)
    rot = payload.get("rotate")
    if rot and props.apply_rotate:
        v = _view_to_world(Vector((rot[0] * k, rot[1] * k, rot[2] * k)))
        if v is None:
            v = Vector((rot[0] * k, rot[1] * k, rot[2] * k))
        # Axial vector → rotation: angle = |v|, axis = v̂. (Bug found live
        # 2026-09-12: to_track_quat on a near-zero vector returns an
        # arbitrary LARGE rotation — a still hand emitted tiny deltas every
        # frame and the object spun insanely fast forever. Zero-length must
        # be skipped, not converted.)
        angle = v.length
        if angle > 1e-6:
            delta = Quaternion(v.normalized(), angle).to_matrix().to_4x4()
            obj.matrix_world = delta @ obj.matrix_world
    scale = payload.get("scale")
    if scale is not None and props.apply_scale and scale != 1.0:
        obj.scale = tuple(s * (1.0 + (scale - 1.0) * k) for s in obj.scale)
    tr = payload.get("translate")
    if tr and props.apply_translate:
        obj.location = (
            obj.location[0] + tr[0] * k,
            obj.location[1] + tr[1] * k,
            obj.location[2] + tr[2] * k,
        )


# ------------------------------------------------------------------- operator

class GESTUREFORGE_OT_listen(Operator):
    """Start/stop receiving UDP gesture commands (background app timer)"""

    bl_idname = "gestureforge.listen"
    bl_label = "GestureForge Listen"
    bl_description = (
        "Receive hand-gesture commands from the vision process "
        "(works even when this Blender window is not focused)"
    )

    def execute(self, context):
        props = context.scene.gestureforge
        if props.listening:
            return self.stop_listening(context)
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind(("127.0.0.1", props.port))
        except OSError as exc:
            self.report({"ERROR"}, f"cannot bind UDP {props.port}: {exc}")
            sock.close()
            return {"CANCELLED"}
        sock.setblocking(False)
        _receiver["sock"] = sock
        props.listening = True
        props.last_seq = -1
        props.vision_connected = False
        props.packets_seen = 0
        props.stale_dropped = 0
        # App timer: fires even when Blender is unfocused.
        bpy.app.timers.register(_drain_and_apply)
        self.report({"INFO"}, f"GestureForge listening on UDP {props.port}")
        return {"FINISHED"}

    def stop_listening(self, context):
        props = context.scene.gestureforge
        props.listening = False
        props.vision_connected = False
        sock = _receiver["sock"]
        _receiver["sock"] = None
        if sock is not None:
            sock.close()
        if bpy.app.timers.is_registered(_drain_and_apply):
            bpy.app.timers.unregister(_drain_and_apply)
        self.report({"INFO"}, "GestureForge stopped")
        return {"FINISHED"}


# ----------------------------------------------------------------------- UI

class GESTUREFORGE_PT_panel(Panel):
    bl_label = "GestureForge"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "GestureForge"

    def draw(self, context):
        props = context.scene.gestureforge
        layout = self.layout
        layout.prop(props, "target_object")
        layout.prop(props, "port")
        row = layout.row()
        row.prop(props, "apply_rotate")
        row.prop(props, "apply_scale")
        row.prop(props, "apply_translate")
        layout.prop(props, "sensitivity")
        layout.operator("gestureforge.listen",
                        text="Stop" if props.listening else "Start Listening",
                        icon="PAUSE" if props.listening else "PLAY")
        box = layout.box()
        box.label(text=f"vision: {'connected' if props.vision_connected else 'not seen'}",
                  icon="LINKED" if props.vision_connected else "UNLINKED")
        box.label(text=f"packets applied: {props.packets_seen}")
        box.label(text=f"stale dropped: {props.stale_dropped}")


# -------------------------------------------------------------- registration

classes = (GestureForgeProperties, GESTUREFORGE_OT_listen, GESTUREFORGE_PT_panel)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)
    bpy.types.Scene.gestureforge = PointerProperty(type=GestureForgeProperties)


def unregister():
    del bpy.types.Scene.gestureforge
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)


if __name__ == "__main__":
    register()
