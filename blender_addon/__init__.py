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


# ------------------------------------------------------------------- operator

class GESTUREFORGE_OT_listen(Operator):
    """Start/stop receiving UDP gesture commands (modal timer)"""

    bl_idname = "gestureforge.listen"
    bl_label = "GestureForge Listen"
    bl_description = "Receive hand-gesture commands from the vision process"

    _timer = None
    _sock = None

    def modal(self, context, event):
        props = context.scene.gestureforge
        if not props.listening or event.type == "ESC":
            return self.finish(context)
        if event.type == "TIMER":
            self.drain(context)
        return {"PASS_THROUGH"}

    def drain(self, context):
        """Non-blocking drain, newest-wins (mirrors communication/receiver.py)."""
        props = context.scene.gestureforge
        newest = None
        high = props.last_seq
        while True:
            try:
                data, _addr = self._sock.recvfrom(MAX_DGRAM)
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
        if newest is None:
            return
        props.last_seq = high
        self.apply(context, newest)

    def apply(self, context, msg):
        props = context.scene.gestureforge
        mtype = msg.get("type")
        payload = msg.get("payload", {})

        if mtype == TYPE_HELLO:
            props.vision_connected = True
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

        rot = payload.get("rotate")
        if rot and props.apply_rotate:
            obj.rotation_mode = "XYZ"
            obj.rotation_euler = (
                obj.rotation_euler[0] + rot[0] * k,
                obj.rotation_euler[1] + rot[1] * k,
                obj.rotation_euler[2] + rot[2] * k,
            )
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

    def execute(self, context):
        props = context.scene.gestureforge
        if props.listening:
            return self.finish(context)
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            self._sock.bind(("127.0.0.1", props.port))
        except OSError as exc:
            self.report({"ERROR"}, f"cannot bind UDP {props.port}: {exc}")
            self._sock.close()
            self._sock = None
            return {"CANCELLED"}
        self._sock.setblocking(False)
        props.listening = True
        props.last_seq = -1
        props.vision_connected = False
        props.packets_seen = 0
        props.stale_dropped = 0
        wm = context.window_manager
        self._timer = wm.event_timer_add(1.0 / 60.0, window=context.window)
        wm.modal_handler_add(self)
        self.report({"INFO"}, f"GestureForge listening on UDP {props.port}")
        return {"RUNNING_MODAL"}

    def finish(self, context):
        props = context.scene.gestureforge
        props.listening = False
        props.vision_connected = False
        if self._timer is not None:
            context.window_manager.event_timer_remove(self._timer)
            self._timer = None
        if self._sock is not None:
            self._sock.close()
            self._sock = None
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
