"""Render close-up review shots from build/desk.blend.
Blender -b build/desk.blend -P blender/debug_views.py -- [samples] [view names...]"""
import bpy, math, os, sys
from mathutils import Vector

ARGS = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
S = int(ARGS[0]) if ARGS else 24
ONLY = ARGS[1:]
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "build", "views")
os.makedirs(OUT, exist_ok=True)


def B(p):
    return Vector((p[0], -p[2], p[1]))


VIEWS = {
    "main": ((0.1, 5.4, 4.7), (0, 0.1, -0.05), 38),
    "candle": ((-1.6, 2.4, 1.6), (-3.05, 0.8, -1.35), 40),
    "inkwell": ((1.9, 1.6, 2.6), (3.05, 0.6, 0.45), 40),
    "books": ((2.0, 2.2, 0.4), (3.1, 0.35, -2.6), 45),
    "watch": ((-2.4, 1.6, 2.0), (-3.2, 0.0, 0.7), 40),
    "letter": ((2.4, 1.8, 3.3), (3.3, 0.0, 1.5), 40),
    "journal": ((0.9, 1.2, 3.4), (0.3, 0.1, 1.2), 45),
}
sc = bpy.context.scene
sc.cycles.samples = S
sc.render.resolution_x = 960
sc.render.resolution_y = 600
cam = sc.camera
for name, (pos, tgt, fov) in VIEWS.items():
    if ONLY and name not in ONLY:
        continue
    cam.location = B(pos)
    cam.rotation_euler = (B(tgt) - cam.location).to_track_quat("-Z", "Y").to_euler()
    cam.data.angle_y = math.radians(fov)
    sc.render.filepath = os.path.join(OUT, name + ".png")
    bpy.ops.render.render(write_still=True)
    print("VIEW", name)
