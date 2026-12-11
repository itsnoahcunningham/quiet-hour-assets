"""The Quiet Hour - desk scene builder.

Run:
  /Applications/Blender.app/Contents/MacOS/Blender -b --factory-startup -P blender/build_desk.py -- [--quick] [--samples N] [--no-render] [--no-export]

Builds every object from scratch, bakes procedural detail to image textures,
exports models/desk.glb (three.js r128 friendly) and renders models/preview.png.

All geometry below is written in THREE.JS coordinates (x right, y up, z toward
the viewer). B() converts to Blender (Z up); the glTF exporter (+Y up) converts back.
"""
import bpy
import bmesh
import math
import os
import sys
import time

import numpy as np
from mathutils import Matrix, Vector

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import texlib as T  # noqa: E402

ARGS = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
QUICK = "--quick" in ARGS
SAMPLES = int(ARGS[ARGS.index("--samples") + 1]) if "--samples" in ARGS else (64 if QUICK else 512)
DO_RENDER = "--no-render" not in ARGS
DO_EXPORT = "--no-export" not in ARGS
TEXDIR = os.path.join(ROOT, "build", "textures")
MODELDIR = os.path.join(ROOT, "models")
os.makedirs(TEXDIR, exist_ok=True)
os.makedirs(MODELDIR, exist_ok=True)

TAU = 2 * math.pi
RNG = np.random.default_rng(1915)
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)


def TS(n):
    """Texture size helper: halve in quick mode."""
    return max(64, n // 2) if QUICK else n


def B(p):
    return (p[0], -p[2], p[1])


C3 = Matrix(((1, 0, 0), (0, 0, -1), (0, 1, 0)))  # three -> blender


# --------------------------------------------------------------------------- scene

def reset_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.unit_settings.scale_length = 1.0
    sc.render.engine = "CYCLES"
    try:
        prefs = bpy.context.preferences.addons["cycles"].preferences
        prefs.compute_device_type = "METAL"
        prefs.get_devices()
        for d in prefs.devices:
            d.use = True
        sc.cycles.device = "GPU"
        log("Cycles devices:", [d.name for d in prefs.devices if d.use])
    except Exception as e:  # pragma: no cover
        log("GPU setup failed, CPU:", e)
    world = bpy.data.worlds.new("World")
    sc.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes["Background"]
    bg.inputs[0].default_value = (0.006, 0.0045, 0.0035, 1)
    bg.inputs[1].default_value = 1.0
    for name in ("Export", "PreviewOnly"):
        c = bpy.data.collections.new(name)
        sc.collection.children.link(c)
    return sc


def coll(name="Export"):
    return bpy.data.collections[name]


# --------------------------------------------------------------------------- mesh builder

class MB:
    """Accumulates verts (three coords), faces, material indices and optional UVs."""

    def __init__(self):
        self.v, self.f, self.m, self.uv = [], [], [], []

    def add(self, verts, faces, mat=0, uv=None):
        o = len(self.v)
        self.v.extend(verts)
        for f in faces:
            self.f.append([i + o for i in f])
            self.m.append(mat)
            if uv is None:
                self.uv.append(None)
            elif callable(uv):
                self.uv.append([uv(verts[i]) for i in f])
            else:
                self.uv.append([uv[i] for i in f])
        return o

    def build(self, name, mats, smooth=True, sharp_deg=None, weld=1e-6, collection="Export"):
        me = bpy.data.meshes.new(name)
        me.from_pydata([B(p) for p in self.v], [], self.f)
        layer = me.uv_layers.new(name="UVMap")
        uvd = layer.data
        for poly, fuv in zip(me.polygons, self.uv):
            if fuv:
                for k, li in enumerate(poly.loop_indices):
                    uvd[li].uv = fuv[k]
        me.polygons.foreach_set("material_index", self.m)
        for m in mats:
            me.materials.append(m)
        if weld:
            bm = bmesh.new()
            bm.from_mesh(me)
            bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=weld)
            bmesh.ops.dissolve_degenerate(bm, edges=bm.edges, dist=1e-7)
            bm.to_mesh(me)
            bm.free()
        if smooth:
            me.shade_smooth()
            if sharp_deg is not None:
                me.set_sharp_from_angle(angle=math.radians(sharp_deg))
        else:
            me.shade_flat()
        me.validate()
        ob = bpy.data.objects.new(name, me)
        coll(collection).objects.link(ob)
        return ob


def lathe(profile, n, center=(0, 0, 0), a0=0.0, rfun=None):
    """Revolve [(r, y)] around the vertical axis through center. Profile order:
    start at the axis bottom, go outward, up the outside, over the top inward.
    rfun(i, angle, r, y) -> (r, y) may perturb points."""
    cx, cy, cz = center
    verts, faces = [], []
    for i, (r, y) in enumerate(profile):
        for j in range(n):
            a = a0 + TAU * j / n
            rr, yy = (r, y) if rfun is None else rfun(i, a, r, y)
            verts.append((cx + rr * math.cos(a), cy + yy, cz + rr * math.sin(a)))
    for i in range(len(profile) - 1):
        for j in range(n):
            j2 = (j + 1) % n
            faces.append([i * n + j, (i + 1) * n + j, (i + 1) * n + j2, i * n + j2])
    return verts, faces


def norm(v):
    v = np.asarray(v, float)
    return v / (np.linalg.norm(v) + 1e-12)


def catmull(points, per=8):
    P = [np.asarray(p, float) for p in points]
    P = [P[0] + (P[0] - P[1])] + P + [P[-1] + (P[-1] - P[-2])]
    out = []
    for i in range(1, len(P) - 2):
        p0, p1, p2, p3 = P[i - 1], P[i], P[i + 1], P[i + 2]
        for k in range(per):
            t = k / per
            out.append(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t
                              + (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3))
    out.append(P[-2])
    return out


def tube(path, radius, segs=12, cap_start=True, cap_end=True, closed=False, normals=None, sx=None):
    """Sweep a circle along path. radius: float or list. normals: optional list of
    frame normals. sx: optional list of (scale_n, scale_b) for elliptic sections."""
    path = [np.asarray(p, float) for p in path]
    n = len(path)
    rad = radius if isinstance(radius, (list, tuple, np.ndarray)) else [radius] * n
    tans = []
    for i in range(n):
        if closed:
            t = path[(i + 1) % n] - path[i - 1]
        else:
            t = path[min(i + 1, n - 1)] - path[max(i - 1, 0)]
        tans.append(norm(t))
    if normals is None:
        ref = np.array([0, 1, 0.0]) if abs(tans[0][1]) < 0.9 else np.array([1, 0, 0.0])
        nn = norm(ref - tans[0] * np.dot(ref, tans[0]))
        normals = []
        for i in range(n):
            nn = norm(nn - tans[i] * np.dot(nn, tans[i]))
            normals.append(nn)
    verts, faces = [], []
    for i in range(n):
        t = tans[i]
        nv = norm(np.asarray(normals[i]) - t * np.dot(normals[i], t))
        bv = np.cross(t, nv)
        s1, s2 = sx[i] if sx else (1, 1)
        for j in range(segs):
            a = TAU * j / segs
            p = path[i] + rad[i] * (math.cos(a) * nv * s1 + math.sin(a) * bv * s2)
            verts.append(tuple(p))
    rings = n if closed else n - 1
    for i in range(rings):
        i2 = (i + 1) % n
        for j in range(segs):
            j2 = (j + 1) % segs
            faces.append([i * segs + j, i * segs + j2, i2 * segs + j2, i2 * segs + j])
    if not closed:
        if cap_start:
            faces.append([j for j in reversed(range(segs))])
        if cap_end:
            faces.append([(n - 1) * segs + j for j in range(segs)])
    return verts, faces


def box(x0, x1, y0, y1, z0, z1):
    v = [(x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1),
         (x0, y1, z0), (x1, y1, z0), (x1, y1, z1), (x0, y1, z1)]
    f = [[0, 1, 2, 3], [4, 7, 6, 5], [0, 4, 5, 1], [1, 5, 6, 2], [2, 6, 7, 3], [3, 7, 4, 0]]
    return v, f


def xform(verts, origin=(0, 0, 0), rot_y=0.0, scale=(1, 1, 1)):
    """Scale, rotate about +y (three) by rot_y radians, then translate."""
    c, s = math.cos(rot_y), math.sin(rot_y)
    out = []
    for x, y, z in verts:
        x, y, z = x * scale[0], y * scale[1], z * scale[2]
        out.append((origin[0] + c * x + s * z, origin[1] + y, origin[2] - s * x + c * z))
    return out


def frame_xform(verts, origin, X, Y, Z):
    X, Y, Z = (np.asarray(a, float) for a in (X, Y, Z))
    o = np.asarray(origin, float)
    return [tuple(o + p[0] * X + p[1] * Y + p[2] * Z) for p in verts]


def bevel_mesh_edges(ob, width, segments=3, angle_deg=30):
    me = ob.data
    bm = bmesh.new()
    bm.from_mesh(me)
    edges = [e for e in bm.edges if e.is_manifold and e.calc_face_angle(0) > math.radians(angle_deg)]
    bmesh.ops.bevel(bm, geom=edges, offset=width, segments=segments, profile=0.5, affect="EDGES",
                    clamp_overlap=True)
    bm.to_mesh(me)
    bm.free()


# --------------------------------------------------------------------------- materials & images

def gltf_output_group():
    from io_scene_gltf2.blender.com.material_helpers import create_settings_group, get_gltf_node_name
    name = get_gltf_node_name()
    if name in bpy.data.node_groups:
        return bpy.data.node_groups[name]
    return create_settings_group(name)


def save_image(arr, name, colorspace="sRGB", alpha=False, fmt="PNG"):
    """arr: (H, W, 3|4) float in [0,1]; row 0 = bottom."""
    arr = np.clip(np.asarray(arr, np.float32), 0, 1)
    h, w = arr.shape[:2]
    if arr.shape[2] == 3:
        arr = np.dstack([arr, np.ones((h, w), np.float32)])
    if name in bpy.data.images:
        bpy.data.images.remove(bpy.data.images[name])
    img = bpy.data.images.new(name, w, h, alpha=alpha)
    img.colorspace_settings.name = colorspace
    img.pixels.foreach_set(arr.ravel())
    ext = ".png" if fmt == "PNG" else ".jpg"
    path = os.path.join(TEXDIR, name + ext)
    img.filepath_raw = path
    img.file_format = fmt
    img.save()
    img.update()
    img.alpha_mode = "STRAIGHT" if alpha else "NONE"
    return img


def pbr_material(name, color=None, orm=None, normal=None, base=(0.8, 0.8, 0.8), rough=0.5, metal=0.0,
                 normal_strength=1.0, alpha_clip=False, double_sided=False, blend_alpha=None,
                 emission=None, emission_strength=1.0, sss=0.0, sss_radius=(0.3, 0.15, 0.06), spec=0.5,
                 coat=0.0, sheen=0.0, ior=1.5):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nodes, links = nt.nodes, nt.links
    for n in list(nodes):
        nodes.remove(n)
    out = nodes.new("ShaderNodeOutputMaterial")
    out.location = (600, 0)
    bsdf = nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (250, 0)
    links.new(bsdf.outputs[0], out.inputs[0])
    bsdf.inputs["Base Color"].default_value = (*srgb2lin(base), 1)
    bsdf.inputs["Roughness"].default_value = rough
    bsdf.inputs["Metallic"].default_value = metal
    bsdf.inputs["IOR"].default_value = ior
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = spec
    if color is not None:
        t = nodes.new("ShaderNodeTexImage")
        t.image = color
        t.location = (-400, 250)
        links.new(t.outputs["Color"], bsdf.inputs["Base Color"])
        if alpha_clip:
            rnd = nodes.new("ShaderNodeMath")
            rnd.operation = "ROUND"
            rnd.location = (-100, 120)
            links.new(t.outputs["Alpha"], rnd.inputs[0])
            links.new(rnd.outputs[0], bsdf.inputs["Alpha"])
    if orm is not None:
        t = nodes.new("ShaderNodeTexImage")
        t.image = orm
        t.location = (-700, -50)
        sep = nodes.new("ShaderNodeSeparateColor")
        sep.location = (-400, -50)
        links.new(t.outputs["Color"], sep.inputs[0])
        links.new(sep.outputs[1], bsdf.inputs["Roughness"])
        links.new(sep.outputs[2], bsdf.inputs["Metallic"])
        g = nodes.new("ShaderNodeGroup")
        g.node_tree = gltf_output_group()
        g.location = (250, -500)
        links.new(sep.outputs[0], g.inputs["Occlusion"])
    if normal is not None:
        t = nodes.new("ShaderNodeTexImage")
        t.image = normal
        t.location = (-700, -350)
        nm = nodes.new("ShaderNodeNormalMap")
        nm.location = (-400, -350)
        nm.inputs["Strength"].default_value = normal_strength
        links.new(t.outputs["Color"], nm.inputs["Color"])
        links.new(nm.outputs[0], bsdf.inputs["Normal"])
    if blend_alpha is not None:
        bsdf.inputs["Alpha"].default_value = blend_alpha
        m.surface_render_method = "BLENDED"
    if emission is not None:
        bsdf.inputs["Emission Color"].default_value = (*srgb2lin(emission), 1)
        bsdf.inputs["Emission Strength"].default_value = emission_strength
    if sss:
        bsdf.inputs["Subsurface Weight"].default_value = sss
        bsdf.inputs["Subsurface Radius"].default_value = sss_radius
        bsdf.inputs["Subsurface Scale"].default_value = 0.04
    if coat:
        bsdf.inputs["Coat Weight"].default_value = coat
        bsdf.inputs["Coat Roughness"].default_value = 0.25
    if sheen:
        bsdf.inputs["Sheen Weight"].default_value = sheen
    m.use_backface_culling = not double_sided
    return m


def srgb2lin(c):
    c = np.asarray(c, float)
    return tuple(np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4))


def placeholder(name, base, rough=0.5, metal=0.0):
    return pbr_material(name, base=base, rough=rough, metal=metal)


# --------------------------------------------------------------------------- baking

def select_only(ob):
    bpy.ops.object.select_all(action="DESELECT")
    ob.select_set(True)
    bpy.context.view_layer.objects.active = ob


def smart_uv(ob, angle=60, margin=0.006):
    select_only(ob)
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.smart_project(angle_limit=math.radians(angle), island_margin=margin, area_weight=0.6,
                             scale_to_bounds=False)
    bpy.ops.object.mode_set(mode="OBJECT")


def _bake(ob, w, h, kind, slot_builder, samples=4, margin=8, only_slots=None):
    """slot_builder(nodes, links, slot_index) -> socket feeding the emission colour
    (EMIT) or the height (NORMAL); ignored for AO. Returns (h, w, 4) float array."""
    sc = bpy.context.scene
    img = bpy.data.images.new(f"__bake_{ob.name}_{kind}", w, h, float_buffer=True, alpha=False)
    img.colorspace_settings.name = "Non-Color"
    orig = [s.material for s in ob.material_slots]
    temps = []
    dummy = bpy.data.images.new("__bake_dummy", 8, 8, float_buffer=True) if only_slots is not None else None
    for si, slot in enumerate(ob.material_slots):
        m = bpy.data.materials.new(f"__tmp_{si}")
        m.use_nodes = True
        nt = m.node_tree
        nodes, links = nt.nodes, nt.links
        for n in list(nodes):
            nodes.remove(n)
        out = nodes.new("ShaderNodeOutputMaterial")
        if kind == "EMIT":
            em = nodes.new("ShaderNodeEmission")
            em.inputs[1].default_value = 1.0
            sock = slot_builder(nodes, links, si)
            if isinstance(sock, tuple):
                em.inputs[0].default_value = (*sock, 1)
            else:
                links.new(sock, em.inputs[0])
            links.new(em.outputs[0], out.inputs[0])
        else:
            bs = nodes.new("ShaderNodeBsdfPrincipled")
            links.new(bs.outputs[0], out.inputs[0])
            if kind == "NORMAL" and slot_builder is not None:
                res = slot_builder(nodes, links, si)
                if res is not None:
                    hsock, strength, dist = res
                    bump = nodes.new("ShaderNodeBump")
                    bump.inputs["Strength"].default_value = strength
                    bump.inputs["Distance"].default_value = dist
                    links.new(hsock, bump.inputs["Height"])
                    links.new(bump.outputs[0], bs.inputs["Normal"])
        tex = nodes.new("ShaderNodeTexImage")
        tex.image = img if (only_slots is None or si in only_slots) else dummy
        tex.select = True
        nodes.active = tex
        slot.material = m
        temps.append(m)
    select_only(ob)
    sc.cycles.samples = samples
    sc.render.bake.margin = margin
    sc.render.bake.margin_type = "EXTEND"
    kw = dict(type=kind, use_clear=True, margin=margin)
    if kind == "EMIT":
        pass
    if kind == "NORMAL":
        kw.update(normal_space="TANGENT")
    bpy.ops.object.bake(**kw)
    buf = np.empty(w * h * 4, np.float32)
    img.pixels.foreach_get(buf)
    for slot, m in zip(ob.material_slots, orig):
        slot.material = m
    for m in temps:
        bpy.data.materials.remove(m)
    bpy.data.images.remove(img)
    if dummy is not None:
        bpy.data.images.remove(dummy)
    return buf.reshape(h, w, 4)


def bake_ao(ob, w, h, distance=0.5, samples=None, hide=(), only_slots=None):
    sc = bpy.context.scene
    sc.world.light_settings.distance = distance
    hidden = []
    for o in hide:
        if o and not o.hide_render:
            o.hide_render = True
            hidden.append(o)
    arr = _bake(ob, w, h, "AO", None, samples=samples or (32 if QUICK else 128), only_slots=only_slots)
    for o in hidden:
        o.hide_render = False
    return arr[..., 0]


def _obj_coord(nodes):
    tc = nodes.new("ShaderNodeTexCoord")
    return tc.outputs["Object"]


def _noise(nodes, links, scale, detail=4.0, rough=0.55, coord=None):
    n = nodes.new("ShaderNodeTexNoise")
    n.inputs["Scale"].default_value = scale
    n.inputs["Detail"].default_value = detail
    n.inputs["Roughness"].default_value = rough
    if coord is not None:
        links.new(coord, n.inputs["Vector"])
    return n.outputs["Fac"]


def bake_channels_a(ob, w, h):
    """R fine noise, G medium noise, B edge (convexity) mask from the Bevel node."""
    def build(nodes, links, si):
        co = _obj_coord(nodes)
        r = _noise(nodes, links, 70.0, 5.0, 0.6, co)
        g = _noise(nodes, links, 9.0, 6.0, 0.55, co)
        bev = nodes.new("ShaderNodeBevel")
        bev.samples = 16
        bev.inputs["Radius"].default_value = 0.012
        geo = nodes.new("ShaderNodeNewGeometry")
        dot = nodes.new("ShaderNodeVectorMath")
        dot.operation = "DOT_PRODUCT"
        links.new(bev.outputs[0], dot.inputs[0])
        links.new(geo.outputs["Normal"], dot.inputs[1])
        inv = nodes.new("ShaderNodeMath")
        inv.operation = "SUBTRACT"
        inv.inputs[0].default_value = 1.0
        links.new(dot.outputs["Value"], inv.inputs[1])
        mul = nodes.new("ShaderNodeMath")
        mul.operation = "MULTIPLY"
        mul.use_clamp = True
        mul.inputs[1].default_value = 6.0
        links.new(inv.outputs[0], mul.inputs[0])
        comb = nodes.new("ShaderNodeCombineColor")
        links.new(r, comb.inputs[0])
        links.new(g, comb.inputs[1])
        links.new(mul.outputs[0], comb.inputs[2])
        return comb.outputs[0]
    return _bake(ob, w, h, "EMIT", build, samples=4)


def bake_channels_b(ob, w, h, voronoi_scale=260.0, wave_scale=80.0):
    """R leather grain (voronoi distance-to-edge), G large noise, B horizontal page lines."""
    def build(nodes, links, si):
        co = _obj_coord(nodes)
        vor = nodes.new("ShaderNodeTexVoronoi")
        vor.feature = "DISTANCE_TO_EDGE"
        vor.inputs["Scale"].default_value = voronoi_scale
        links.new(co, vor.inputs["Vector"])
        g = _noise(nodes, links, 1.6, 3.0, 0.5, co)
        wav = nodes.new("ShaderNodeTexWave")
        wav.wave_type = "BANDS"
        wav.bands_direction = "Z"
        wav.inputs["Scale"].default_value = wave_scale
        wav.inputs["Distortion"].default_value = 1.5
        wav.inputs["Detail"].default_value = 2.0
        links.new(co, wav.inputs["Vector"])
        comb = nodes.new("ShaderNodeCombineColor")
        links.new(vor.outputs["Distance"], comb.inputs[0])
        links.new(g, comb.inputs[1])
        links.new(wav.outputs["Fac"], comb.inputs[2])
        return comb.outputs[0]
    return _bake(ob, w, h, "EMIT", build, samples=4)


def bake_ids(ob, w, h):
    def build(nodes, links, si):
        return ((si + 0.5) / 16.0, 0.0, 0.0)
    arr = _bake(ob, w, h, "EMIT", build, samples=1, margin=8)
    return np.clip(np.floor(arr[..., 0] * 16.0), 0, 15).astype(np.int32)


def bake_bump_normal(ob, w, h, bumps):
    """bumps: list per slot of None or (kind, scale, strength, distance)."""
    def build(nodes, links, si):
        spec = bumps[si] if si < len(bumps) else None
        if spec is None:
            return None
        kind, scale, strength, dist = spec
        co = _obj_coord(nodes)
        if kind == "noise":
            s = _noise(nodes, links, scale, 6.0, 0.6, co)
        elif kind == "voronoi":
            vor = nodes.new("ShaderNodeTexVoronoi")
            vor.feature = "DISTANCE_TO_EDGE"
            vor.inputs["Scale"].default_value = scale
            links.new(co, vor.inputs["Vector"])
            s = vor.outputs["Distance"]
        elif kind == "wave":
            wav = nodes.new("ShaderNodeTexWave")
            wav.wave_type = "BANDS"
            wav.bands_direction = "Z"
            wav.inputs["Scale"].default_value = scale
            wav.inputs["Distortion"].default_value = 1.5
            links.new(co, wav.inputs["Vector"])
            s = wav.outputs["Fac"]
        else:
            return None
        return s, strength, dist
    return _bake(ob, w, h, "NORMAL", build, samples=4)[..., :3]


def finish_generic(ob, size, recipes, ao_dist=0.4, hide=(), sss=0.0, extra=None, normal_strength=1.0):
    """Generic prop texturing. recipes: list per material slot of dict(kind, color, ...).
    Produces one material with colour / ORM / normal textures."""
    w = h = size
    log(f"  texturing {ob.name} @ {size}")
    ids = bake_ids(ob, w, h)
    A = bake_channels_a(ob, w, h)
    Bc = bake_channels_b(ob, w, h)
    ao = bake_ao(ob, w, h, distance=ao_dist, hide=hide)
    nrm = bake_bump_normal(ob, w, h, [r.get("bump") for r in recipes])
    fine, med, edge = A[..., 0], A[..., 1], A[..., 2]
    grain, large, lines = Bc[..., 0], Bc[..., 1], Bc[..., 2]
    col = np.zeros((h, w, 3), np.float32)
    rough = np.zeros((h, w), np.float32)
    metal = np.zeros((h, w), np.float32)
    for si, r in enumerate(recipes):
        msk = ids == si
        if not msk.any():
            continue
        c, ro, me = compose(r, fine, med, edge, grain, large, lines, ao)
        col[msk] = c[msk]
        rough[msk] = ro[msk]
        metal[msk] = me[msk]
    name = ob.name
    cimg = save_image(col, f"{name}_color")
    oimg = save_image(np.dstack([ao, rough, metal]), f"{name}_orm", colorspace="Non-Color")
    nimg = save_image(nrm, f"{name}_normal", colorspace="Non-Color")
    mat = pbr_material(f"{name}_mat", color=cimg, orm=oimg, normal=nimg, sss=sss,
                       normal_strength=normal_strength, **(extra or {}))
    me = ob.data
    me.materials.clear()
    me.materials.append(mat)
    me.polygons.foreach_set("material_index", [0] * len(me.polygons))
    return mat


def compose(r, fine, med, edge, grain, large, lines, ao):
    kind = r["kind"]
    base = np.array(r["color"], np.float32)
    one = np.ones_like(fine)
    if kind == "brass":
        tarnish = np.array(r.get("tarnish", (0.24, 0.19, 0.10)), np.float32)
        occl = np.clip((1 - ao) * 1.4 + (med - 0.5) * 0.5 + (large - 0.5) * 0.4, 0, 1)
        c = T.mix(base * (0.9 + 0.2 * fine[..., None]), tarnish, occl ** 1.3 * r.get("tarnish_amt", 0.85))
        polish = np.clip(edge * 1.5, 0, 1)
        c = T.mix(c, base * 1.12, polish * 0.6)
        ro = np.clip(r.get("rough", 0.26) + 0.22 * occl + 0.08 * (fine - 0.5) - 0.12 * polish, 0.08, 1)
        me = np.clip(1.0 - 0.25 * occl ** 2, 0, 1)
    elif kind == "wax":
        c = base * (0.94 + 0.10 * med[..., None] + 0.03 * fine[..., None])
        c = T.mix(c, base * 0.86, np.clip(1 - ao, 0, 1) * 0.5)
        ro = np.clip(r.get("rough", 0.42) + 0.12 * (fine - 0.5) + 0.06 * (med - 0.5), 0.05, 1)
        me = 0 * one
    elif kind == "glass":
        smudge = T.smoothstep(0.55, 0.75, med) * T.smoothstep(0.35, 0.7, fine)
        c = base * (1 + 0.15 * (fine[..., None] - 0.5))
        ro = np.clip(r.get("rough", 0.04) + 0.18 * smudge, 0.02, 1)
        me = 0 * one
    elif kind == "leather":
        crease = 1 - T.smoothstep(0.0, 0.12, grain)
        mott = (large - 0.5) * 0.35 + (med - 0.5) * 0.25
        c = base * (1 + mott[..., None]) * (1 - 0.25 * crease[..., None])
        wear = np.clip(edge * 1.8 * (0.6 + 0.8 * fine), 0, 1)
        c = T.mix(c, np.array(r.get("worn", base * 1.7 + 0.05), np.float32), wear * 0.75)
        c = c * (0.75 + 0.25 * ao[..., None])
        ro = np.clip(r.get("rough", 0.55) + 0.12 * crease - 0.2 * wear + 0.05 * (fine - 0.5), 0.2, 1)
        me = 0 * one
    elif kind == "gilt":
        wear = np.clip(edge * 1.5 + (fine - 0.6), 0, 1)
        c = T.mix(base * (0.9 + 0.2 * fine[..., None]), np.array((0.18, 0.08, 0.05)), wear * 0.6)
        ro = np.clip(0.32 + 0.2 * wear, 0, 1)
        me = np.clip(1 - wear * 0.8, 0, 1)
    elif kind == "paper":
        ln = r.get("lines", 0.0)
        c = base * (1 + 0.06 * (med[..., None] - 0.5) + 0.05 * (fine[..., None] - 0.5))
        c = c * (1 - ln * 0.18 * (1 - lines[..., None]))
        fox = T.smoothstep(0.72, 0.85, large * 0.6 + fine * 0.4)
        c = T.mix(c, base * np.array((0.82, 0.70, 0.52)), fox * 0.35)
        c = c * (0.8 + 0.2 * ao[..., None])
        ro = np.clip(0.82 + 0.06 * (fine - 0.5), 0, 1)
        me = 0 * one
    elif kind == "plain":
        c = base * (1 + r.get("var", 0.08) * (med[..., None] - 0.5) * 2)
        c = c * (1 - r.get("ao_tint", 0.3) * (1 - ao[..., None]))
        ro = np.clip(r.get("rough", 0.5) + 0.06 * (fine - 0.5), 0, 1)
        me = r.get("metal", 0.0) * one
    else:
        raise ValueError(kind)
    return np.clip(c, 0, 1), ro, me


# --------------------------------------------------------------------------- objects

def page_height(x):
    ax = abs(x)
    if ax < 0.02:
        return 0.12
    u = (ax - 0.02) / 2.0
    return 0.12 + 0.16 * (1 - math.exp(-10 * u)) - 0.045 * u * u


PB_TOP_GAP = 0.003  # PageBlock top sits this far below the live page surface


def pb_top(x):
    ax = abs(x)
    if ax >= 0.02:
        return page_height(x) - PB_TOP_GAP
    t = ax / 0.02
    return 0.12 - PB_TOP_GAP - 0.014 * (1 - t * t) ** 2  # gutter crease


def build_desk():
    log("Desk")
    X0, X1, Z0, Z1, Y0 = -7.0, 7.0, -5.5, 3.5, -0.32
    mb = MB()
    nx, nz = 2, 2
    uvf = lambda p: ((p[0] - X0) / (X1 - X0), (p[2] - Z0) / (Z1 - Z0))
    v, f = box(X0, X1, Y0, 0.0, Z0, Z1)
    mb.add(v, f, 0, uv=uvf)
    mat_top = placeholder("Walnut_tmp", (0.25, 0.15, 0.09))
    ob = mb.build("Desk", [mat_top], smooth=True, sharp_deg=50)
    bevel_mesh_edges(ob, 0.035, segments=4)
    me = ob.data
    # side UVs: map along length so the grain runs along the edge
    uvl = me.uv_layers[0].data
    for poly in me.polygons:
        n = poly.normal  # blender coords
        if n.z > 0.5:
            mi = 0
        else:
            mi = 1
        poly.material_index = mi
        for li in poly.loop_indices:
            co = me.vertices[me.loops[li].vertex_index].co
            x3, y3, z3 = co.x, co.z, -co.y
            if mi == 0:
                uvl[li].uv = ((x3 - X0) / (X1 - X0), (z3 - Z0) / (Z1 - Z0))
            elif abs(n.x) > abs(n.y):
                uvl[li].uv = ((z3 - Z0) / (Z1 - Z0), 0.5 + y3 * 0.15)
            else:
                uvl[li].uv = ((x3 - X0) / (X1 - X0), 0.5 + y3 * 0.15)
    me.materials.append(placeholder("Walnut_edge_tmp", (0.2, 0.12, 0.08)))
    me.shade_smooth()
    me.set_sharp_from_angle(angle=math.radians(50))
    return ob


def desk_textures(ob, hide):
    N = TS(2048)
    log("  desk wood texture", N)
    X0, X1, Z0, Z1 = -7.0, 7.0, -5.5, 3.5
    u = (np.arange(N, dtype=np.float32) + 0.5) / N
    X, Z = np.meshgrid(X0 + (X1 - X0) * u, Z0 + (Z1 - Z0) * u)
    pw = 9.0 / 8
    pid = np.floor((Z - Z0) / pw)
    zp = (Z - Z0) - pid * pw
    rng = np.random.default_rng(7)
    joints = rng.uniform(-5.5, 5.5, 8)
    has_joint = rng.random(8) < 0.6
    jx = np.where(has_joint[pid.astype(int)], joints[pid.astype(int)], 99.0)
    seg = pid * 2 + (X > jx)
    seg_r = np.random.default_rng(11).random(64)
    segi = seg.astype(int)
    tone = 0.86 + 0.26 * seg_r[segi]
    phase = np.random.default_rng(12).random(64)[segi] * 10
    cen = np.random.default_rng(13).uniform(0.2, 0.9, 64)[segi]
    warp = T.fbm(X * 0.22 + seg * 3.1, zp * 1.4 + seg * 5.7, seed=3, octaves=4)
    warp2 = T.fbm(X * 1.2 + seg * 2.0, zp * 4.0, seed=4, octaves=3)
    # flat-sawn rings: distance from a wandering pith line, stretched along x
    d = np.sqrt((zp - cen + 0.35 * (warp - 0.5)) ** 2 + (0.018 * (X - phase)) ** 2 + 0.02)
    ringf = 26.0
    ring = (d * ringf + 0.6 * warp2 + phase) % 1.0
    late = T.smoothstep(0.55, 0.92, ring) * (1 - T.smoothstep(0.95, 1.0, ring))
    pores = T.fbm(X * 14.0 + seg * 13.0, Z * 160.0, seed=5, octaves=3)
    fine = T.fbm(X * 4.0 + seg * 7.0, Z * 70.0, seed=6, octaves=4)
    figure = T.fbm(X * 0.6, Z * 6.0, seed=8, octaves=3)
    base = np.array((0.235, 0.15, 0.10), np.float32)
    dark = np.array((0.11, 0.065, 0.042), np.float32)
    light = np.array((0.34, 0.23, 0.15), np.float32)
    col = T.mix(base, dark, late * 0.7)
    col = T.mix(col, light, T.smoothstep(0.6, 0.85, figure) * 0.35 * (1 - late))
    col = col * (0.88 + 0.24 * fine[..., None]) * (0.93 + 0.12 * pores[..., None])
    col = col * tone[..., None]
    # broad patina: darker toward the back, lighter worn zone where hands rest
    patina = T.fbm(X * 0.15, Z * 0.2, seed=9, octaves=4)
    col = col * (0.8 + 0.35 * patina[..., None])
    wearzone = np.exp(-((X / 3.2) ** 2) - ((Z - 2.6) / 1.1) ** 2)
    col = T.mix(col, col * 1.18, wearzone * 0.5)
    height = -0.6 * late - 0.25 * (pores < 0.35) + 0.15 * fine
    rough = 0.36 + 0.18 * late + 0.1 * (pores < 0.35) - 0.08 * wearzone
    # plank seams and butt joints
    seam_d = np.minimum(zp, pw - zp)
    jd = np.abs(X - jx)
    gap = np.maximum(T.smoothstep(0.006, 0.0, seam_d), T.smoothstep(0.006, 0.0, jd))
    col = T.mix(col, np.array((0.03, 0.018, 0.012)), gap * 0.9)
    height = height - 3.0 * gap
    rough = rough + 0.3 * gap
    # scratches
    scr = np.zeros_like(X)
    srng = np.random.default_rng(21)
    px_per_x = N / (X1 - X0)
    px_per_z = N / (Z1 - Z0)
    for k in range(260):
        cx = srng.uniform(-6.8, 6.8)
        cz = srng.uniform(-5.3, 3.3)
        if abs(cx) < 2.3 and -1.7 < cz < 2.0 and srng.random() < 0.7:
            continue  # mostly hidden under the journal anyway
        L = srng.uniform(0.04, 0.45) * (1.6 if srng.random() < 0.2 else 1)
        a = srng.normal(0, 0.5) if srng.random() < 0.6 else srng.uniform(0, math.pi)
        x0, z0 = cx - math.cos(a) * L / 2, cz - math.sin(a) * L / 2
        x1, z1 = cx + math.cos(a) * L / 2, cz + math.sin(a) * L / 2
        wdt = srng.uniform(0.0015, 0.004)
        i0 = int(max(0, (min(x0, x1) - X0 - 0.02) * px_per_x))
        i1 = int(min(N, (max(x0, x1) - X0 + 0.02) * px_per_x + 1))
        j0 = int(max(0, (min(z0, z1) - Z0 - 0.02) * px_per_z))
        j1 = int(min(N, (max(z0, z1) - Z0 + 0.02) * px_per_z + 1))
        if i1 <= i0 or j1 <= j0:
            continue
        dd = T.seg_dist(X[j0:j1, i0:i1], Z[j0:j1, i0:i1], x0, z0, x1, z1)
        s = T.smoothstep(wdt, 0.0, dd) * srng.uniform(0.25, 0.8)
        scr[j0:j1, i0:i1] = np.maximum(scr[j0:j1, i0:i1], s)
    col = T.mix(col, col * 1.45 + 0.02, scr * 0.6)
    height = height - 0.8 * scr
    rough = rough + 0.15 * scr
    # old marks: a faint cup ring and ink specks near the inkwell
    rr = np.sqrt((X - 4.6) ** 2 + (Z + 0.6) ** 2)
    ringmark = np.exp(-((rr - 0.26) / 0.012) ** 2) * (0.5 + 0.5 * T.fbm(X * 8, Z * 8, seed=31, octaves=3))
    col = T.mix(col, col * 0.7, ringmark * 0.5)
    rough = rough + 0.12 * ringmark
    ink = np.zeros_like(X)
    irng = np.random.default_rng(41)
    for k in range(14):
        ang = irng.uniform(0, TAU)
        dist = irng.uniform(0.3, 0.9)
        ix, iz = 2.95 + math.cos(ang) * dist, 0.55 + math.sin(ang) * dist * 0.8
        if ix < 2.45:
            continue
        rad = irng.uniform(0.006, 0.02)
        ink = np.maximum(ink, T.smoothstep(rad, rad * 0.6, np.sqrt((X - ix) ** 2 + (Z - iz) ** 2)))
    col = T.mix(col, np.array((0.02, 0.02, 0.03)), ink * 0.85)
    rough = rough - 0.15 * ink
    nrm = T.normal_from_height(height, 0.12 * N / 2048)
    ao = bake_ao(ob, N, N, distance=0.7, hide=hide, only_slots=[0])
    orm = np.dstack([ao, np.clip(rough, 0.05, 1), np.zeros_like(ao)])
    cimg = save_image(np.clip(col, 0, 1), "Desk_color")
    oimg = save_image(orm, "Desk_orm", colorspace="Non-Color")
    nimg = save_image(nrm, "Desk_normal", colorspace="Non-Color")
    top = pbr_material("Desk_walnut", color=cimg, orm=oimg, normal=nimg, coat=0.0)
    edge = pbr_material("Desk_walnut_edge", color=cimg, normal=nimg, rough=0.45)
    ob.data.materials[0] = top
    ob.data.materials[1] = edge


def build_cover():
    log("JournalCover")
    hx, hz, r, th = 2.21, 1.54, 0.09, 0.06
    # rounded-rect outline, counter-clockwise seen from above (+y)
    outline = []
    corners = [(hx - r, hz - r, 0), (-(hx - r), hz - r, 90), (-(hx - r), -(hz - r), 180), (hx - r, -(hz - r), 270)]
    # walk so that the polygon is CCW when viewed from +y (x right, z down on screen => use angle in x/-z)
    for cx, cz, a0 in corners:
        for k in range(9):
            a = math.radians(a0 + 90 * k / 8)
            outline.append((cx + r * math.cos(a), cz + r * math.sin(a)))
    # edge profile: (inset, y)
    prof = [(0.0, 0.004), (0.0, 0.04), (0.004, 0.053), (0.012, 0.059), (0.022, 0.06)]
    n = len(outline)
    verts = []
    cx_all = [p[0] for p in outline]
    for inset, y in prof:
        for (x, z) in outline:
            # move inward along the outward normal of the rounded rect
            nx_, nz_ = x - max(min(x, hx - r), -(hx - r)), z - max(min(z, hz - r), -(hz - r))
            ln = math.hypot(nx_, nz_) or 1
            verts.append((x - nx_ / ln * inset, y, z - nz_ / ln * inset))
    faces = []
    # outline order: corner (hx-r, hz-r) angle 0..90 goes from +x toward +z: that is clockwise
    # when seen from +y in three (x right, z toward viewer). Build faces then fix normals.
    for i in range(len(prof) - 1):
        for j in range(n):
            j2 = (j + 1) % n
            faces.append([i * n + j, i * n + j2, (i + 1) * n + j2, (i + 1) * n + j])
    # top cap: triangulate as a fan from a centre grid is fine (flat)
    c_idx = len(verts)
    verts.append((0.0, 0.06, 0.0))
    top0 = (len(prof) - 1) * n
    for j in range(n):
        faces.append([c_idx, top0 + (j + 1) % n, top0 + j])
    mb = MB()
    uvf = lambda p: ((p[0] + hx) / (2 * hx), (p[2] + hz) / (2 * hz))
    mb.add(verts, faces, 0, uv=uvf)
    ob = mb.build("JournalCover", [placeholder("Leather_tmp", (0.12, 0.24, 0.21))], smooth=True, sharp_deg=40)
    fix_normals(ob, up_check=True)
    # subdivide the top fan into a grid so the AO bake has enough resolution in the
    # interpolation (fan triangles are fine for flat shading; AO is per-texel anyway)
    return ob


def fix_normals(ob, up_check=False):
    me = ob.data
    bm = bmesh.new()
    bm.from_mesh(me)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(me)
    bm.free()
    if up_check:
        # ensure the biggest face points up (+Z in blender)
        big = max(me.polygons, key=lambda p: p.area)
        if big.normal.z < 0:
            for p in me.polygons:
                p.flip()
    me.update()


def cover_textures(ob, hide):
    W, H = TS(2048), TS(1024)
    log("  leather texture", W, H)
    hx, hz, r = 2.21, 1.54, 0.09
    X, Z = np.meshgrid(-hx + 2 * hx * (np.arange(W, dtype=np.float32) + 0.5) / W,
                       -hz + 2 * hz * (np.arange(H, dtype=np.float32) + 0.5) / H)
    ed = -T.sdf_roundrect(X, Z, hx, hz, r)  # distance inside from the outer edge
    F1, F2 = T.worley(X / 0.016, Z / 0.016, seed=5)
    crease = 1 - T.smoothstep(0.0, 0.18, F2 - F1)
    F1b, F2b = T.worley(X / 0.05 + 3, Z / 0.05, seed=6)
    crease2 = 1 - T.smoothstep(0.0, 0.08, F2b - F1b)
    mott = T.fbm(X * 1.2, Z * 1.2, seed=7, octaves=5)
    fine = T.fbm(X * 30, Z * 30, seed=8, octaves=3)
    base = np.array((0.122, 0.239, 0.212), np.float32)  # #1f3d36
    col = base * (0.78 + 0.45 * mott[..., None]) * (0.92 + 0.12 * fine[..., None])
    col = col * (1 - 0.22 * crease[..., None]) * (1 - 0.15 * crease2[..., None])
    # wear: edges, corners, random scuffs
    edgewear = T.smoothstep(0.045, 0.0, ed) * (0.55 + 0.6 * T.fbm(X * 9, Z * 9, seed=9, octaves=4))
    cdist = np.sqrt((np.abs(X) - (hx - r)) ** 2 + (np.abs(Z) - (hz - r)) ** 2)
    cornerwear = T.smoothstep(0.35, 0.0, cdist) * (np.abs(X) > hx - r) * (np.abs(Z) > hz - r)
    scuff = T.smoothstep(0.66, 0.8, T.fbm(X * 3.5 + 11, Z * 3.5, seed=10, octaves=5)) * 0.6
    wear = np.clip(edgewear + 0.5 * cornerwear + scuff * (ed < 0.25), 0, 1)
    worn = np.array((0.30, 0.36, 0.27), np.float32)
    col = T.mix(col, worn * (0.8 + 0.4 * fine[..., None]), wear * 0.7)
    height = 0.6 * (1 - crease) + 0.3 * (1 - crease2) + 0.2 * fine
    rough = 0.58 + 0.1 * crease - 0.18 * wear + 0.04 * (fine - 0.5)
    # blind-tooled line and saddle stitching
    tool = T.smoothstep(0.004, 0.0, np.abs(ed - 0.115))
    col = col * (1 - 0.35 * tool[..., None])
    height = height - 1.2 * tool
    rough = rough - 0.1 * tool
    inset = 0.062
    sl = np.abs(ed - inset)
    on_h = (np.abs(X) <= hx - r)
    on_v = (np.abs(Z) <= hz - r)
    param = np.where(on_h & (np.abs(Z) > hz - 0.3), X, np.where(on_v, Z, np.arctan2(Z, X) * 0.12))
    dash = ((param / 0.048) % 1.0)
    stitch_on = T.smoothstep(0.0, 0.08, dash) * T.smoothstep(0.66, 0.58, dash)
    thread = T.smoothstep(0.0055, 0.003, sl) * stitch_on
    hole = T.smoothstep(0.004, 0.0, sl) * (T.smoothstep(0.08, 0.0, np.abs(dash - 0.62)) + T.smoothstep(0.06, 0.0, dash))
    thread_col = np.array((0.80, 0.73, 0.57), np.float32)
    twist = 0.85 + 0.15 * np.sin((dash * 9 + sl * 900))
    col = T.mix(col, thread_col * twist[..., None], thread * 0.95)
    col = col * (1 - 0.5 * np.clip(hole, 0, 1)[..., None] * (1 - thread[..., None]))
    groove = T.smoothstep(0.007, 0.0, sl)
    height = height - 0.8 * groove + 1.6 * thread
    rough = np.where(thread > 0.5, 0.7, rough)
    nrm = T.normal_from_height(height, 0.9 * W / 2048)
    ao = bake_ao(ob, W, H, distance=0.25, hide=hide)
    orm = np.dstack([ao, np.clip(rough, 0.1, 1), np.zeros_like(ao)])
    cimg = save_image(np.clip(col, 0, 1), "JournalCover_color")
    oimg = save_image(orm, "JournalCover_orm", colorspace="Non-Color")
    nimg = save_image(nrm, "JournalCover_normal", colorspace="Non-Color")
    mat = pbr_material("JournalCover_leather", color=cimg, orm=oimg, normal=nimg)
    ob.data.materials[0] = mat


def build_pageblock():
    log("PageBlock")
    # x samples: dense near the spine where the curve is steep
    xs = [0.0, 0.006, 0.012, 0.017, 0.02]
    k = 70
    for i in range(1, k + 1):
        t = i / k
        xs.append(0.02 + 2.0 * (t ** 1.7))
    xs = sorted(set([-x for x in xs] + xs))
    nzs = 14
    zs = [-1.4 + 2.8 * j / nzs for j in range(nzs + 1)]
    yb = 0.06
    mb = MB()
    # top grid; UV top half of the atlas
    verts, faces = [], []
    nxv = len(xs)
    for z in zs:
        for x in xs:
            verts.append((x, pb_top(x), z))
    for j in range(len(zs) - 1):
        for i in range(nxv - 1):
            a = j * nxv + i
            faces.append([a, a + nxv, a + nxv + 1, a + 1])
    mb.add(verts, faces, 0, uv=lambda p: ((p[0] + 2.02) / 4.04, 0.5 + 0.5 * (p[2] + 1.4) / 2.8))

    def side_uv_head(p):
        top = pb_top(p[0])
        return ((p[0] + 2.02) / 4.04, 0.5 * (p[1] - yb) / max(top - yb, 1e-4))

    # head (z=-1.4) and tail (z=+1.4) faces following the curve
    for zc, flip in ((-1.4, True), (1.4, False)):
        verts, faces = [], []
        for x in xs:
            verts.append((x, yb, zc))
            verts.append((x, pb_top(x), zc))
        for i in range(nxv - 1):
            a = 2 * i
            q = [a, a + 2, a + 3, a + 1]
            faces.append(q[::-1] if flip else q)
        mb.add(verts, faces, 0, uv=side_uv_head)
    # fore-edges at |x| = 2.02 (very slightly bowed)
    for sgn in (-1, 1):
        verts, faces = [], []
        top = pb_top(2.02)
        for z in zs:
            verts.append((sgn * 2.02, yb, z))
            verts.append((sgn * 2.02, top, z))
        for j in range(len(zs) - 1):
            a = 2 * j
            q = [a, a + 1, a + 3, a + 2]
            faces.append(q if sgn > 0 else q[::-1])
        mb.add(verts, faces, 0, uv=lambda p: ((p[2] + 1.4) / 2.8, 0.5 * (p[1] - yb) / (top - yb)))
    ob = mb.build("PageBlock", [placeholder("Paper_tmp", (0.9, 0.85, 0.72))], smooth=True, sharp_deg=60)
    fix_normals(ob, up_check=True)
    return ob


def pageblock_textures(ob):
    N = TS(1024)
    log("  page block texture", N)
    u = (np.arange(N, dtype=np.float32) + 0.5) / N
    U, V = np.meshgrid(u, u)
    edge = V < 0.5
    s = np.clip(V * 2, 0, 1)
    paper_edge = np.array((0.86, 0.80, 0.665), np.float32)
    k = s * 90 + 0.9 * T.fbm(U * 6, s * 4, seed=3, octaves=3)
    line = 1 - T.smoothstep(0.0, 0.35, np.minimum(k % 1.0, 1 - k % 1.0))
    sheet = np.floor(k)
    sheet_tone = T.vnoise(sheet * 7.13, U * 3, seed=4)
    ce = paper_edge * (0.93 + 0.1 * sheet_tone[..., None]) * (1 - 0.22 * line[..., None])
    ce = ce * (1 - 0.12 * T.smoothstep(0.75, 1.0, s)[..., None])  # dust toward the top edge
    fox = T.smoothstep(0.7, 0.82, T.fbm(U * 20, s * 3, seed=5, octaves=4))
    ce = T.mix(ce, np.array((0.62, 0.48, 0.32)), fox * 0.3)
    sv = np.clip((V - 0.5) * 2, 0, 1)
    pt = np.array((0.93, 0.895, 0.80), np.float32)
    ct = pt * (0.97 + 0.05 * T.fbm(U * 12, sv * 8, seed=6, octaves=5)[..., None])
    col = np.where(edge[..., None], ce, ct)
    height = np.where(edge, -line * 1.0 + 0.2 * sheet_tone, 0.05 * T.fbm(U * 200, sv * 140, seed=7, octaves=2))
    nrm = T.normal_from_height(height, 0.8)
    cimg = save_image(np.clip(col, 0, 1), "PageBlock_color")
    nimg = save_image(nrm, "PageBlock_normal", colorspace="Non-Color")
    mat = pbr_material("PageBlock_paper", color=cimg, normal=nimg, rough=0.85, spec=0.3)
    ob.data.materials[0] = mat


def build_ribbon():
    log("Ribbon")
    pts = [(0.0, 0.103, 0.75), (0.0, 0.106, 1.15), (0.0, 0.112, 1.37), (0.004, 0.118, 1.405),
           (0.01, 0.10, 1.415), (0.016, 0.075, 1.425), (0.025, 0.0645, 1.46), (0.04, 0.0625, 1.52),
           (0.05, 0.052, 1.552), (0.058, 0.022, 1.57), (0.07, 0.004, 1.605), (0.1, 0.0018, 1.7),
           (0.16, 0.0018, 1.86), (0.27, 0.0018, 2.0), (0.40, 0.0018, 2.09)]
    path = catmull(pts, 6)
    w = 0.04  # half width
    verts, faces, uvs = [], [], []
    s = 0.0
    n = len(path)
    for i, p in enumerate(path):
        if i:
            s += float(np.linalg.norm(path[i] - path[i - 1]))
        t = norm(path[min(i + 1, n - 1)] - path[max(i - 1, 0)])
        side = norm(np.array([1.0, 0, 0]) - t * t[0])
        if i == n - 1:
            side = norm(np.cross([0, 1, 0], t)) * -1
        lift = 0.0
        for c in (-1, 0, 1):
            q = p + side * w * c
            if i == n - 1 and c != 0:
                q = q + t * 0.06  # swallowtail notch
            verts.append(tuple(q))
            uvs.append(((c + 1) / 2, s))
    for i in range(n - 1):
        for c in range(2):
            a = i * 3 + c
            faces.append([a, a + 1, a + 4, a + 3])
    mb = MB()
    mb.add(verts, faces, 0, uv=uvs)
    mat = pbr_material("Ribbon_satin", base=(0.42, 0.035, 0.05), rough=0.36, double_sided=True, sheen=0.15)
    ob = mb.build("Ribbon", [mat], smooth=True)
    # make it face up
    me = ob.data
    up = sum((p.normal.z for p in me.polygons), 0.0)
    if up < 0:
        for p in me.polygons:
            p.flip()
    return ob


CANDLE = (-3.05, 0.0, -1.35)


def build_chamberstick():
    log("Chamberstick")
    cx, cy, cz = CANDLE
    prof = [(0.0, 0.0), (0.5, 0.0), (0.56, 0.004), (0.595, 0.014), (0.61, 0.035), (0.614, 0.058),
            (0.606, 0.074), (0.592, 0.078), (0.582, 0.07), (0.572, 0.05), (0.545, 0.036), (0.48, 0.03),
            (0.3, 0.028), (0.19, 0.031), (0.15, 0.04), (0.125, 0.058), (0.105, 0.085), (0.098, 0.115),
            (0.104, 0.15), (0.122, 0.178), (0.148, 0.2), (0.17, 0.225), (0.205, 0.245), (0.236, 0.255),
            (0.244, 0.263), (0.238, 0.272), (0.21, 0.274), (0.17, 0.268), (0.152, 0.272), (0.149, 0.262),
            (0.146, 0.235), (0.145, 0.23), (0.0, 0.23)]
    mb = MB()
    v, f = lathe(prof, 72, CANDLE)
    mb.add(v, f, 0)
    # finger loop
    ang = math.atan2(0.8, -0.6)
    rd = np.array([math.cos(ang), 0, math.sin(ang)])
    yh = np.array([0, 1.0, 0])
    plane_n = np.cross(rd, yh)
    center = np.array(CANDLE) + rd * 0.705 + yh * 0.075
    R = 0.1
    path, nrm = [], []
    for k in range(40):
        a = TAU * k / 40
        dirv = math.cos(a) * rd + math.sin(a) * yh
        path.append(center + R * dirv)
        nrm.append(dirv)
    v, f = tube(path, 0.021, 14, closed=True, normals=nrm)
    mb.add(v, f, 0)
    # thumb rest plate on top of the loop
    tp = [(0.0, -0.01), (0.6, -0.008), (0.9, -0.002), (1.0, 0.004), (0.85, 0.01), (0.0, 0.012)]
    v, f = lathe(tp, 28)
    v = [(x * 0.085, y, z * 0.06) for x, y, z in v]
    top = center + yh * (R + 0.012) + rd * 0.03
    v = frame_xform(v, top, rd, yh, plane_n)
    mb.add(v, f, 0)
    mats = [placeholder("Brass_tmp", (0.78, 0.6, 0.33), 0.3, 1.0)]
    ob = mb.build("Chamberstick", mats, smooth=True, sharp_deg=60)
    return ob


def build_candle():
    log("Candle")
    cx, cy, cz = CANDLE
    R = 0.14
    nseg = 120 if not QUICK else 72
    ys = []
    y = 0.23
    while y < 1.5:
        ys.append(y)
        y += 0.03 if y < 0.6 else (0.02 if y < 1.2 else 0.012)
    side = [(R, yy) for yy in ys]
    top = [(R, 1.515), (R * 1.0, 1.535), (R * 0.96, 1.552), (R * 0.88, 1.553), (R * 0.8, 1.535),
           (R * 0.68, 1.513), (R * 0.5, 1.505), (R * 0.28, 1.503), (R * 0.1, 1.503), (0.0, 1.503)]
    prof = [(0.0, 0.23)] + side + top
    n_side_end = 1 + len(side) + 2  # rings that belong to the outer wall (incl. rim start)
    drips = [(0.35, 0.042, 1.08, 0.03), (1.05, 0.032, 1.36, 0.02), (1.55, 0.05, 0.70, 0.034),
             (2.3, 0.036, 1.22, 0.024), (3.05, 0.03, 1.43, 0.015), (3.9, 0.052, 0.92, 0.034),
             (4.75, 0.034, 1.30, 0.022), (5.5, 0.044, 1.02, 0.026)]
    low_a = 1.55  # rim lowest where most wax spilled

    def rf(i, a, r, y):
        if i == 0:
            return r, y
        rim_off = -0.018 * math.exp(-((math.remainder(a - low_a, TAU)) / 0.7) ** 2) \
            + 0.006 * math.sin(3 * a + 1.3) + 0.004 * math.sin(7 * a + 0.4)
        if i >= 1 + len(side):  # top region
            j = i - (1 + len(side))
            fall = max(0.0, 1 - j / 6)
            y = y + rim_off * (0.4 + 0.6 * fall) if y > 1.508 else y
            r = r * (1 + 0.012 * math.sin(5 * a + 2.0))
            # drips continue over the rim
            for (da, wd, ye, amp) in drips:
                d = math.remainder(a - da, TAU) * R
                r += amp * 0.6 * math.exp(-(d / (wd * 1.3)) ** 2) * fall
            return r, y
        # side wall
        rr = r * (1 + 0.004 * math.sin(4 * a + 9 * y) + 0.003 * math.sin(11 * a))
        for (da, wd, ye, amp) in drips:
            d = math.remainder(a - da, TAU) * R
            wd_eff = wd * (1 + 0.6 * max(0, (1.5 - y) / max(1.5 - ye, 0.05)) * 0.3)
            across = math.exp(-(d / (wd_eff * (1 + 0.25 * math.sin(y * 37 + da * 5)))) ** 2)
            if y >= ye:
                along = 1 + 0.35 * math.exp(-((y - (ye + 0.02)) / 0.018) ** 2)
            else:
                along = math.exp(-((ye - y) / 0.008) ** 2)
            rr += amp * across * along
        if y > 1.45:  # wax builds up just under the rim
            rr += 0.006 * (y - 1.45) / 0.05
        return rr, y

    v, f = lathe(prof, nseg, CANDLE, rfun=rf)
    mb = MB()
    # material slots: 0 = wax wall, 1 = melted pool
    pool_start = (1 + len(side) + 5) * nseg
    mb = MB()
    o = mb.add(v, [], 0)
    for fc in f:
        mi = 1 if min(fc) >= pool_start else 0
        mb.f.append([i + o for i in fc])
        mb.m.append(mi)
        mb.uv.append(None)
    # wax drops on the dish
    drng = np.random.default_rng(5)
    for k in range(3):
        a = 1.55 + drng.uniform(-0.6, 0.6)
        rr = drng.uniform(0.24, 0.42)
        rad = drng.uniform(0.016, 0.034)
        dp = [(0.0, 0.0), (rad * 0.9, 0.0), (rad, 0.002), (rad * 0.8, 0.005), (rad * 0.45, 0.007), (0.0, 0.0075)]
        vv, ff = lathe(dp, 18, (cx + math.cos(a) * rr, 0.027, cz + math.sin(a) * rr))
        mb.add(vv, ff, 0)
    mats = [placeholder("Wax_tmp", (0.93, 0.86, 0.68), 0.45), placeholder("WaxPool_tmp", (0.95, 0.88, 0.7), 0.1)]
    ob = mb.build("Candle", mats, smooth=True, sharp_deg=None)
    return ob


def build_wick():
    log("Wick")
    cx, cy, cz = CANDLE
    pts = [(cx, 1.49, cz), (cx + 0.002, 1.53, cz), (cx + 0.006, 1.575, cz + 0.002), (cx + 0.016, 1.605, cz + 0.006),
           (cx + 0.028, 1.62, cz + 0.01)]
    path = catmull(pts, 5)
    n = len(path)
    radii = [0.0085 * (1 - 0.35 * (i / (n - 1)) ** 2) for i in range(n)]
    v, f = tube(path, radii, 10)
    # UV: v along the wick so the charred colour can be split by height
    mb = MB()
    o = mb.add(v, [], 0)
    for fc in f:
        ymean = np.mean([v[i][1] for i in fc])
        mb.f.append([i + o for i in fc])
        mb.m.append(1 if ymean > 1.545 else 0)
        mb.uv.append(None)
    mats = [pbr_material("Wick_cotton", base=(0.55, 0.5, 0.42), rough=0.9),
            pbr_material("Wick_char", base=(0.03, 0.025, 0.022), rough=0.85)]
    return mb.build("Wick", mats, smooth=True)


INK = (2.95, 0.0, 0.55)


def build_inkwell():
    log("Inkwell")
    mb = MB()
    # slot 0 brass, 1 glass, 2 ink
    plinth = [(0.0, 0.0), (0.275, 0.0), (0.282, 0.012), (0.276, 0.026), (0.258, 0.034), (0.235, 0.036)]
    v, f = lathe(plinth, 8, INK, a0=math.pi / 8)
    mb.add(v, f, 0)
    glass = [(0.0, 0.035), (0.228, 0.035), (0.236, 0.05), (0.238, 0.27), (0.228, 0.292), (0.19, 0.318),
             (0.14, 0.338), (0.118, 0.346), (0.0, 0.346)]
    v, f = lathe(glass, 8, INK, a0=math.pi / 8)
    mb.add(v, f, 1)
    collar = [(0.0, 0.33), (0.112, 0.33), (0.127, 0.338), (0.132, 0.352), (0.128, 0.372), (0.124, 0.398),
              (0.128, 0.41), (0.124, 0.421), (0.112, 0.426), (0.096, 0.424), (0.087, 0.414), (0.085, 0.39),
              (0.084, 0.352), (0.0, 0.352)]
    v, f = lathe(collar, 48, INK)
    mb.add(v, f, 0)
    inkd = [(0.0, 0.358), (0.0845, 0.358)]
    v, f = lathe(inkd, 32, INK)
    # flip so it faces up (profile goes outward on top)
    f = [fc[::-1] for fc in f]
    mb.add(v, f, 2)
    # hinged lid, built closed then rotated about the hinge axis (parallel to x) at the back
    lid = [(0.0, 0.0), (0.128, 0.0), (0.134, 0.008), (0.13, 0.018), (0.11, 0.03), (0.07, 0.042),
           (0.035, 0.047), (0.03, 0.056), (0.036, 0.07), (0.03, 0.082), (0.0, 0.086)]
    v, f = lathe(lid, 40, (0, 0, 0))
    hinge_y, hinge_z = 0.427, -0.132
    phi = math.radians(-108)
    out = []
    for x, y, z in v:
        y0, z0 = y + 0.004, z - hinge_z  # relative to hinge (lid sits on rim at y ~ 0.427)
        yr = y0 * math.cos(phi) - z0 * math.sin(phi)
        zr = y0 * math.sin(phi) + z0 * math.cos(phi)
        out.append((INK[0] + x, hinge_y + yr, INK[2] + hinge_z + zr))
    mb.add(out, f, 0)
    # hinge knuckle
    hp = [(INK[0] - 0.05, hinge_y, INK[2] + hinge_z - 0.004), (INK[0] + 0.05, hinge_y, INK[2] + hinge_z - 0.004)]
    v, f = tube(hp, 0.014, 12)
    mb.add(v, f, 0)
    # small strap connecting the hinge to the collar
    v, f = box(INK[0] - 0.035, INK[0] + 0.035, 0.36, hinge_y, INK[2] - 0.14, INK[2] - 0.122)
    mb.add(v, f, 0)
    mats = [placeholder("InkBrass_tmp", (0.78, 0.6, 0.33), 0.3, 1.0),
            placeholder("InkGlass_tmp", (0.03, 0.05, 0.045), 0.04),
            placeholder("Ink_tmp", (0.005, 0.005, 0.008), 0.03)]
    ob = mb.build("Inkwell", mats, smooth=True, sharp_deg=30)
    return ob


QUILL_TIP = (2.955, 0.365, 0.548)
QUILL_DIR = (0.40, 0.90, -0.14)


def build_quill():
    log("Quill")
    L = 2.4
    # shaft (local coords: tip at origin, +y along the shaft)
    def bend(y):
        return 0.07 * max(0.0, (y - 0.6) / 1.8) ** 2

    ys = [0.0, 0.01, 0.025, 0.045, 0.07, 0.1, 0.14, 0.2, 0.3, 0.45, 0.6, 0.7]
    ys += [0.7 + (2.39 - 0.7) * k / 30 for k in range(1, 31)]
    path, radii, sx = [], [], []
    for y in ys:
        path.append((bend(y), y, 0.0))
        if y < 0.1:
            rr = 0.0005 + 0.0185 * (y / 0.1) ** 0.75
            sx.append((1.0, 0.55 + 0.45 * y / 0.1))
        elif y < 0.7:
            rr = 0.019 + 0.002 * (y - 0.1) / 0.6
            sx.append((1.0, 1.0))
        else:
            t = (y - 0.7) / 1.69
            rr = 0.021 * (1 - t) + 0.0025 * t
            sx.append((1.0, 0.85))
        radii.append(rr)
    v, f = tube(path, radii, 12, cap_start=False, normals=[(0, 0, 1)] * len(path), sx=sx)
    v[0:12] = [(0.0, 0.0, 0.0)] * 12  # sharpen the nib to the exact origin
    mb = MB()
    segs = 12
    uvs = []
    for i in range(len(path)):
        for j in range(segs):
            uvs.append((j / segs, path[i][1] / L))
    mb.add(v, f, 0, uv=uvs)
    # vane card: columns across, rows along
    y0, y1 = 0.55, 2.385
    xl, xr = -0.135, 0.245
    cols = [xl, xl * 0.66, xl * 0.33, -0.004, 0.0, 0.004, xr * 0.33, xr * 0.66, xr]
    rows = 28
    verts, faces, uv = [], [], []
    for rI in range(rows + 1):
        y = y0 + (y1 - y0) * rI / rows
        for x in cols:
            droop = -0.045 * (abs(x) / 0.24) ** 1.5 - 0.01 * (abs(x) / 0.24)
            curl = 0.03 * (x / 0.24) * ((y - y0) / (y1 - y0))
            verts.append((bend(y) + x, y - 0.06 * (abs(x) / 0.24) ** 2, droop + curl))
            uv.append(((x - xl) / (xr - xl), (y - y0) / (y1 - y0)))
    nc = len(cols)
    for rI in range(rows):
        for c in range(nc - 1):
            a = rI * nc + c
            faces.append([a, a + 1, a + nc + 1, a + nc])
    mb.add(verts, faces, 1, uv=uv)
    shaft_img, vane_img = quill_textures((0.0 - xl) / (xr - xl))
    m_shaft = pbr_material("Quill_shaft", color=shaft_img, rough=0.35, coat=0.3)
    m_vane = pbr_material("Quill_vane", color=vane_img, rough=0.6, alpha_clip=True, double_sided=True, sheen=0.4)
    ob = mb.build("Quill", [m_shaft, m_vane], smooth=True)
    # place: origin at nib tip, local +y (three) = shaft
    Y = norm(QUILL_DIR)
    cam = np.array([0.1, 5.4, 4.7]) - np.array(QUILL_TIP)
    Z = norm(cam - Y * np.dot(cam, Y))
    X = np.cross(Y, Z)
    R3 = Matrix(((X[0], Y[0], Z[0]), (X[1], Y[1], Z[1]), (X[2], Y[2], Z[2])))
    Rb = C3 @ R3 @ C3.transposed()
    ob.matrix_world = Matrix.Translation(Vector(B(QUILL_TIP))) @ Rb.to_4x4()
    return ob


def quill_textures(u_r):
    # shaft strip
    H, W = 512, 32
    v = (np.arange(H, dtype=np.float32) + 0.5) / H
    y = v * 2.4
    col = np.zeros((H, 3), np.float32)
    nib = np.array((0.03, 0.025, 0.03))
    horn = np.array((0.80, 0.70, 0.50))
    white = np.array((0.93, 0.90, 0.83))
    t1 = T.smoothstep(0.06, 0.2, y)
    t2 = T.smoothstep(0.62, 0.78, y)
    col = T.mix(nib, horn, t1)
    col = T.mix(col, white, t2)
    stripe = 1 + 0.05 * np.sin(np.linspace(0, 40, W))
    shaft = col[:, None, :] * stripe[None, :, None]
    shaft_img = save_image(np.clip(shaft, 0, 1), "Quill_shaft_color")
    # vane RGBA
    W, H = 256, 1024
    u = (np.arange(W, dtype=np.float32) + 0.5) / W
    v = (np.arange(H, dtype=np.float32) + 0.5) / H
    U, V = np.meshgrid(u, v)
    side = np.where(U < u_r, -1.0, 1.0)
    dist = np.where(U < u_r, (u_r - U) / u_r, (U - u_r) / (1 - u_r))  # 0 at rachis, 1 at card edge
    # width profile (fraction of card half-width)
    prof_r = np.sin(np.pi * np.clip(V, 0, 1) ** 0.62) ** 0.55 * (1 - 0.15 * V)
    prof_l = np.sin(np.pi * np.clip(V, 0, 1) ** 0.75) ** 0.7 * 0.95
    prof = np.where(side > 0, prof_r, prof_l)
    rag = 0.04 * (T.fbm(V * 40, side * 3, seed=3, octaves=3) - 0.5) + 0.06 * (T.fbm(V * 9, side * 5, seed=4, octaves=3) - 0.5)
    inside = dist < prof * 0.98 + rag
    # barbs: lines sweeping toward the tip
    barb_phase = V * 260 - dist * 55 * np.where(side > 0, 1.0, 0.8)
    barb = 0.5 + 0.5 * np.sin(barb_phase * 2 * np.pi * 0.5)
    # splits in the vane
    splits = np.zeros_like(U, dtype=bool)
    for (vc, sd, w) in [(0.42, 1, 0.012), (0.63, 1, 0.009), (0.55, -1, 0.01), (0.78, 1, 0.008)]:
        line_v = vc + dist * 0.21 * (1 if sd > 0 else 0.17)
        splits |= (np.abs(V - line_v) < w * (0.3 + dist)) & (side == sd) & (dist > 0.18)
    # downy base
    down = T.smoothstep(0.16, 0.0, V)
    fluff = T.fbm(U * 60, V * 120, seed=6, octaves=3)
    alpha = inside & ~splits
    alpha = alpha & ~((down > 0.2) & (fluff < 0.35 + 0.4 * down))
    alpha = alpha & ~((dist > prof * 0.85) & (T.fbm(U * 40, V * 300, seed=7, octaves=2) < 0.42))
    ivory = np.array((0.94, 0.915, 0.86), np.float32)
    warm = np.array((0.62, 0.56, 0.47), np.float32)
    tipshade = T.smoothstep(0.55, 1.0, V) * T.smoothstep(0.3, 1.0, dist) * 0.55
    bars = T.smoothstep(0.55, 0.75, T.fbm(V * 18 - dist * 4, side, seed=8, octaves=2)) * 0.25
    col = ivory * (0.9 + 0.1 * barb[..., None])
    col = T.mix(col, warm, np.clip(tipshade + bars, 0, 1))
    col = col * (0.94 + 0.06 * T.fbm(U * 20, V * 60, seed=9, octaves=3)[..., None])
    rach = np.abs(U - u_r) < 0.012
    col = np.where(rach[..., None], np.array((0.95, 0.93, 0.88)) * (1 - 0.1 * (np.abs(U - u_r) > 0.007))[..., None], col)
    alpha = alpha | (rach & (V > 0.0))
    rgba = np.dstack([np.clip(col, 0, 1), alpha.astype(np.float32)])
    vane_img = save_image(rgba, "Quill_vane_rgba", alpha=True)
    return shaft_img, vane_img


def build_book(mb, L, D, H, origin, rot, slot_leather, slot_pages, slot_gilt, seed):
    rng = np.random.default_rng(seed)
    t = 0.028  # board thickness
    sr = H * 0.5  # spine radius (z)
    zf = D / 2 - sr * 0.6  # where boards meet the spine
    parts = []
    # boards (slight overhang beyond the block)
    for (ya, yb) in ((0.0, t), (H - t, H)):
        v, f = box(-L / 2, L / 2, ya, yb, -D / 2, zf)
        parts.append((v, f, slot_leather))
    # page block
    v, f = box(-L / 2 + 0.03, L / 2 - 0.03, t, H - t, -D / 2 + 0.025, zf)
    parts.append((v, f, slot_pages))
    # rounded spine: half ellipse swept along x
    nsp = 14
    ring = []
    for k in range(nsp + 1):
        a = -math.pi / 2 + math.pi * k / nsp
        ring.append((zf + sr * 0.75 * math.cos(a), H / 2 + (H / 2) * math.sin(a)))
    xs = np.linspace(-L / 2, L / 2, 2)
    verts, faces = [], []
    for x in xs:
        for (z, y) in ring:
            verts.append((x, y, z))
    nr = len(ring)
    for i in range(len(xs) - 1):
        for k in range(nr - 1):
            a = i * nr + k
            faces.append([a, a + 1, a + nr + 1, a + nr])
    # end caps of the spine
    faces.append([k for k in range(nr)][::-1])
    faces.append([(len(xs) - 1) * nr + k for k in range(nr)])
    parts.append((verts, faces, slot_leather))
    # raised bands and a gilt title block
    nb = 4
    for b in range(nb):
        xc = -L / 2 + L * (b + 1) / (nb + 1)
        bv, bf = [], []
        for x in (xc - 0.018, xc + 0.018):
            for (z, y) in ring:
                dz, dy = z - zf, y - H / 2
                ln = math.hypot(dz / (sr * 0.75), dy / (H / 2)) or 1
                bv.append((x, H / 2 + dy * (1 + 0.04), zf + dz + 0.012 * (dz / (sr * 0.75)) / ln))
        for k in range(nr - 1):
            bf.append([k, k + 1, k + nr + 1, k + nr])
        bf.append([k for k in range(nr)][::-1])
        bf.append([nr + k for k in range(nr)])
        parts.append((bv, bf, slot_leather))
    x0 = -L / 2 + L * 1 / (nb + 1) + 0.04
    x1 = -L / 2 + L * 2 / (nb + 1) - 0.04
    lv, lf = [], []
    sub = [r for r in ring if r[1] > H * 0.22 and r[1] < H * 0.78]
    for x in (x0, x1):
        for (z, y) in sub:
            lv.append((x, y, z + 0.004))
    ns = len(sub)
    for k in range(ns - 1):
        lf.append([k, k + 1, k + ns + 1, k + ns])
    parts.append((lv, lf, slot_gilt))
    for v, f, s in parts:
        mb.add(xform(v, origin, rot), f, s)


def build_books():
    log("Props_Books")
    mb = MB()
    # slots: 0 oxblood, 1 brown, 2 green-black, 3 pages, 4 gilt
    build_book(mb, 1.95, 1.35, 0.30, (3.1, 0.0, -2.62), math.radians(6), 0, 3, 4, 1)
    build_book(mb, 1.72, 1.2, 0.26, (3.16, 0.30, -2.58), math.radians(-5), 1, 3, 4, 2)
    build_book(mb, 1.52, 1.06, 0.22, (3.05, 0.56, -2.64), math.radians(13), 2, 3, 4, 3)
    mats = [placeholder("Book_oxblood", (0.33, 0.09, 0.07)), placeholder("Book_brown", (0.30, 0.18, 0.10)),
            placeholder("Book_green", (0.10, 0.15, 0.13)), placeholder("Book_pages", (0.85, 0.79, 0.65)),
            placeholder("Book_gilt", (0.78, 0.6, 0.3), 0.35, 1.0)]
    ob = mb.build("Props_Books", mats, smooth=True, sharp_deg=40)
    fix_normals(ob)
    bevel_mesh_edges(ob, 0.006, segments=2, angle_deg=40)
    return ob


WATCH = (-3.08, 0.0, 0.62)
WATCH_DIR = norm((0.35, 0, -0.94))  # direction of the crown / 12 o'clock


def build_watch():
    log("Props_PocketWatch")
    mb = MB()
    case = [(0.0, 0.0), (0.24, 0.0), (0.285, 0.008), (0.305, 0.026), (0.312, 0.048), (0.306, 0.07),
            (0.293, 0.084), (0.278, 0.091), (0.266, 0.09), (0.258, 0.083), (0.255, 0.075), (0.0, 0.075)]
    v, f = lathe(case, 64, WATCH)
    mb.add(v, f, 0)
    bd = np.array(WATCH_DIR)
    yv = np.array([0, 1.0, 0])
    side = np.cross(yv, bd)
    c = np.array(WATCH) + yv * 0.046
    # pendant + crown + bow
    v, f = tube([c + bd * 0.3, c + bd * 0.355], 0.026, 16)
    mb.add(v, f, 0)
    crown = [(0.0, 0.0), (0.036, 0.0), (0.04, 0.006)] + [(0.04 + 0.003 * (k % 2), 0.006 + 0.0035 * k) for k in range(1, 9)] + [(0.034, 0.038), (0.0, 0.04)]
    v, f = lathe(crown, 24)
    v = frame_xform(v, c + bd * 0.35, side, bd, np.cross(side, bd))
    mb.add(v, f, 0)
    bow_c = c + bd * 0.44 + yv * (-0.03)
    path = []
    for k in range(32):
        a = TAU * k / 32
        path.append(bow_c + 0.068 * (math.cos(a) * bd + math.sin(a) * side))
    v, f = tube(path, 0.011, 10, closed=True, normals=[(p - bow_c) / 0.068 for p in path])
    mb.add(v, f, 0)
    # chain lying on the desk
    start = bow_c + bd * 0.068
    cpts = [start, start + np.array([-0.05, 0, -0.12]), np.array([-3.32, 0, 0.15]), np.array([-3.62, 0, 0.42]),
            np.array([-3.78, 0, 0.86]), np.array([-3.66, 0, 1.22]), np.array([-3.4, 0, 1.38])]
    for p in cpts:
        p[1] = 0.0
    dense = catmull(cpts, 30)
    seglen = np.cumsum([0] + [np.linalg.norm(dense[i] - dense[i - 1]) for i in range(1, len(dense))])
    step = 0.042
    k = 0
    s = 0.0
    while s < seglen[-1] - 0.03:
        i = np.searchsorted(seglen, s)
        p = dense[min(i, len(dense) - 1)]
        tng = norm(dense[min(i + 1, len(dense) - 1)] - dense[max(i - 1, 0)])
        flat = (k % 2 == 0)
        rl = 0.026
        nrm_ = yv if flat else np.cross(tng, yv)
        bin_ = np.cross(nrm_, tng)
        cen = p + yv * (0.0065 if flat else rl * 0.72 + 0.006)
        pth = []
        nn = []
        for q in range(14):
            a = TAU * q / 14
            dirv = math.cos(a) * tng * 1.0 + math.sin(a) * bin_ * 0.62
            pth.append(cen + rl * dirv)
            nn.append(norm(dirv))
        v, f = tube(pth, 0.0055, 6, closed=True, normals=nn)
        mb.add(v, f, 0)
        s += step
        k += 1
    # dial (slot 1) and crystal (slot 2) are separate materials with their own UVs
    dial = [(0.0, 0.0761), (0.256, 0.0761)]
    v, f = lathe(dial, 64, WATCH)
    f = [fc[::-1] for fc in f]
    ux = norm(np.array([-bd[2], 0, bd[0]]))

    def duv(p):
        d = np.array(p) - np.array(WATCH)
        return (0.5 + float(np.dot(d, ux)) / 0.52, 0.5 + float(np.dot(d, bd)) / 0.52)
    mb.add(v, f, 1, uv=duv)
    crys = [(0.262, 0.086), (0.23, 0.097), (0.17, 0.108), (0.09, 0.115), (0.0, 0.117)]
    v, f = lathe(crys, 64, WATCH)
    mb.add(v, f, 2)
    mats = [placeholder("Watch_gold_tmp", (0.85, 0.66, 0.36), 0.25, 1.0)]
    dial_img = dial_texture()
    mats.append(pbr_material("Watch_dial", color=dial_img, rough=0.25, coat=0.5))
    mats.append(pbr_material("Watch_crystal", base=(1, 1, 1), rough=0.03, blend_alpha=0.08, ior=1.5))
    ob = mb.build("Props_PocketWatch", mats, smooth=True, sharp_deg=50)
    return ob


def dial_texture():
    N = TS(1024)
    u = (np.arange(N, dtype=np.float32) + 0.5) / N
    U, V = np.meshgrid(u, u)
    x, y = (U - 0.5) * 2, (V - 0.5) * 2  # [-1,1], +y = 12 o'clock
    r = np.sqrt(x * x + y * y)
    ang = (np.arctan2(x, y)) % TAU  # clockwise from 12
    enamel = np.array((0.93, 0.90, 0.82), np.float32)
    col = enamel * (0.97 + 0.04 * T.fbm(U * 30, V * 30, seed=3, octaves=3)[..., None])
    ink = np.zeros_like(r)
    aa = 1.5 / N * 2
    # chapter ring lines
    for rr, w in ((0.9, 0.006), (0.78, 0.005)):
        ink = np.maximum(ink, T.smoothstep(w + aa, w, np.abs(r - rr)))
    # minute ticks
    m = (ang / TAU * 60) % 1.0
    md = np.minimum(m, 1 - m) * TAU / 60 * r
    ink = np.maximum(ink, ((r > 0.78) & (r < 0.9)) * T.smoothstep(0.007 + aa, 0.007, md))
    # hour batons with a double line at 12
    h = (ang / TAU * 12) % 1.0
    hd = np.minimum(h, 1 - h) * TAU / 12 * r
    ink = np.maximum(ink, ((r > 0.6) & (r < 0.9)) * T.smoothstep(0.022 + aa, 0.022, hd))
    # small seconds sub-dial at 6
    sx_, sy_ = x, y + 0.45
    sr = np.sqrt(sx_ ** 2 + sy_ ** 2)
    ink = np.maximum(ink, T.smoothstep(0.006 + aa, 0.006, np.abs(sr - 0.2)))
    sang = np.arctan2(sx_, sy_) % TAU
    sm = (sang / TAU * 12) % 1.0
    ink = np.maximum(ink, ((sr > 0.16) & (sr < 0.2)) * T.smoothstep(0.008 + aa, 0.008, np.minimum(sm, 1 - sm) * TAU / 12 * sr))
    col = col * (1 - 0.92 * ink[..., None])

    def hand(theta, length, width, tail=0.12, cx=0.0, cy=0.0):
        dx, dy = math.sin(theta), math.cos(theta)
        px, py = x - cx, y - cy
        along = px * dx + py * dy
        perp = np.abs(-px * dy + py * dx)
        tt = np.clip((along + tail) / (length + tail), 0, 1)
        wprof = width * (1 - tt ** 3) * (along > -tail) * (along < length)
        return T.smoothstep(wprof + aa, wprof, perp) * (wprof > 0)
    blued = np.array((0.05, 0.07, 0.14), np.float32)
    # 11:52 - the quiet hour
    hands = np.maximum(hand(TAU * (11 + 52 / 60) / 12, 0.5, 0.035), hand(TAU * 52 / 60, 0.78, 0.022))
    hands = np.maximum(hands, hand(TAU * 20 / 60, 0.17, 0.008, 0.04, 0.0, -0.45))
    hub = T.smoothstep(0.045, 0.035, r)
    hands = np.maximum(hands, hub)
    col = T.mix(col, blued, hands)
    # gold rim outside the enamel
    col = np.where((r > 0.985)[..., None], np.array((0.8, 0.62, 0.34)), col)
    return save_image(np.clip(col, 0, 1), "Watch_dial_color")


LETTER = (3.32, 0.0, 1.55)


def build_letter():
    log("Props_Letter")
    mb = MB()
    Lx, Lz = 1.2, 0.8
    rot = math.radians(-18)
    nx, nz = 16, 10

    def warp(x, z):
        return 0.004 * math.sin(3 * x + 1) * math.cos(4 * z) + 0.003 * (x / Lx) ** 2

    # bottom sheet
    verts, faces = [], []
    for j in range(nz + 1):
        for i in range(nx + 1):
            x = -Lx / 2 + Lx * i / nx
            z = -Lz / 2 + Lz * j / nz
            verts.append((x, 0.0022 + warp(x, z), z))
    for j in range(nz):
        for i in range(nx):
            a = j * (nx + 1) + i
            faces.append([a, a + nx + 1, a + nx + 2, a + 1])
    mb.add(xform(verts, LETTER, rot), faces, 0)
    # folded flap covering the back 62%, joined to the sheet by a rolled fold at -z
    zf0 = -Lz / 2
    flap_d = Lz * 0.62
    verts, faces = [], []
    lift = 0.011
    for j in range(nz + 1):
        for i in range(nx + 1):
            x = -Lx / 2 + Lx * i / nx
            z = zf0 + flap_d * j / nz
            yy = 0.0022 + lift + warp(x, z) * 1.3 + 0.006 * (1 - j / nz) ** 3 + 0.003 * math.sin(i * 0.9) * (j / nz)
            verts.append((x, yy, z))
    for j in range(nz):
        for i in range(nx):
            a = j * (nx + 1) + i
            faces.append([a, a + nx + 1, a + nx + 2, a + 1])
    mb.add(xform(verts, LETTER, rot), faces, 0)
    # fold roll
    roll = []
    nseg = 6
    verts, faces = [], []
    for k in range(nseg + 1):
        a = math.pi / 2 + math.pi * k / nseg
        for i in range(nx + 1):
            x = -Lx / 2 + Lx * i / nx
            verts.append((x, 0.0022 + lift / 2 + (lift / 2) * math.sin(a), zf0 + (lift / 2) * math.cos(a)))
    for k in range(nseg):
        for i in range(nx):
            a = k * (nx + 1) + i
            faces.append([a, a + 1, a + nx + 2, a + nx + 1])
    mb.add(xform(verts, LETTER, rot), faces, 0)
    # wax seal on the flap edge
    sy = 0.0022 + lift + 0.002
    seal = [(0.0, 0.0), (0.1, 0.0), (0.104, 0.004), (0.096, 0.011), (0.083, 0.016), (0.07, 0.0175),
            (0.062, 0.0215), (0.055, 0.0205), (0.05, 0.0165), (0.0, 0.0165)]
    srng = np.random.default_rng(9)
    wob = srng.normal(0, 1, 64)

    def srf(i, a, r, y):
        k = int((a / TAU) * 64) % 64
        if i in (1, 2):
            return r * (1 + 0.06 * wob[k] * 0.5 + 0.04 * math.sin(5 * a)), y
        return r, y
    v, f = lathe(seal, 64, (0, 0, 0), rfun=srf)
    v = [(x, y + sy, z + zf0 + flap_d - 0.005) for x, y, z in v]
    mb.add(xform(v, LETTER, rot), f, 1)
    mats = [placeholder("Letter_paper_tmp", (0.88, 0.82, 0.69), 0.85),
            placeholder("Letter_wax_tmp", (0.45, 0.05, 0.05), 0.35)]
    ob = mb.build("Props_Letter", mats, smooth=True, sharp_deg=50)
    return ob


def build_wall():
    log("Wall")
    mb = MB()
    zw = -7.5
    x0, x1, y0, y1 = -13.0, 13.0, -6.0, 9.0
    verts = [(x0, y0, zw), (x1, y0, zw), (x1, y1, zw), (x0, y1, zw)]
    mb.add(verts, [[0, 1, 2, 3]], 0, uv=lambda p: ((p[0] - x0) / (x1 - x0) * 1.7, (p[1] - y0) / (y1 - y0)))
    # faint window frame on the right
    wx0, wx1, wy0, wy1 = 3.2, 6.6, 1.6, 7.0
    fr = 0.16
    for (a, b, c, d) in ((wx0 - fr, wx1 + fr, wy0 - fr, wy0), (wx0 - fr, wx1 + fr, wy1, wy1 + fr),
                         (wx0 - fr, wx0, wy0, wy1), (wx1, wx1 + fr, wy0, wy1),
                         ((wx0 + wx1) / 2 - 0.05, (wx0 + wx1) / 2 + 0.05, wy0, wy1),
                         (wx0, wx1, (wy0 + wy1) / 2 - 0.05, (wy0 + wy1) / 2 + 0.05),
                         (wx0 - fr - 0.1, wx1 + fr + 0.1, wy0 - fr - 0.08, wy0 - fr)):
        v, f = box(a, b, c, d, zw, zw + 0.12)
        mb.add(v, f, 1, uv=lambda p: (p[0] * 0.1, p[1] * 0.1))
    v = [(wx0, wy0, zw + 0.03), (wx1, wy0, zw + 0.03), (wx1, wy1, zw + 0.03), (wx0, wy1, zw + 0.03)]
    mb.add(v, [[0, 1, 2, 3]], 2, uv=lambda p: (0, 0))
    N = TS(1024)
    u = (np.arange(N, dtype=np.float32) + 0.5) / N
    U, V = np.meshgrid(u, u)
    h = T.fbm(U * 6, V * 6, seed=31, octaves=6) + 0.35 * T.fbm(U * 40, V * 40, seed=32, octaves=3)
    trowel = T.smoothstep(0.55, 0.7, T.fbm(U * 3 + V * 1.5, V * 9, seed=33, octaves=4))
    base = np.array((0.30, 0.27, 0.23), np.float32)
    col = base * (0.8 + 0.35 * h[..., None]) * (1 - 0.08 * trowel[..., None])
    cimg = save_image(np.clip(col, 0, 1), "Wall_color")
    nimg = save_image(T.normal_from_height(h * 3 + trowel, 2.0), "Wall_normal", colorspace="Non-Color")
    mats = [pbr_material("Wall_plaster", color=cimg, normal=nimg, rough=0.92, spec=0.3),
            pbr_material("Wall_frame", base=(0.10, 0.07, 0.05), rough=0.6),
            pbr_material("Wall_window", base=(0.02, 0.03, 0.05), rough=0.1, emission=(0.10, 0.14, 0.24),
                         emission_strength=0.15)]
    return mb.build("Wall", mats, smooth=False)


def add_empty(name, p):
    e = bpy.data.objects.new(name, None)
    e.empty_display_type = "PLAIN_AXES"
    e.empty_display_size = 0.15
    e.location = Vector(B(p))
    coll().objects.link(e)
    return e


# --------------------------------------------------------------------------- preview lighting / camera

def setup_preview():
    sc = bpy.context.scene
    pc = coll("PreviewOnly")
    # flame light at FlameAnchor (1800 K)
    ld = bpy.data.lights.new("FlameLight", "POINT")
    ld.energy = 420.0
    ld.shadow_soft_size = 0.07
    try:
        ld.use_temperature = True
        ld.temperature = 1800
        ld.color = (1, 1, 1)
    except AttributeError:
        ld.use_nodes = True
        nt = ld.node_tree
        bb = nt.nodes.new("ShaderNodeBlackbody")
        bb.inputs[0].default_value = 1800
        nt.links.new(bb.outputs[0], nt.nodes["Emission"].inputs["Color"])
    lo = bpy.data.objects.new("FlameLight", ld)
    lo.location = Vector(B((-3.05, 1.60, -1.35)))
    pc.objects.link(lo)
    # faint cool fill (moonlight through the window, from behind right)
    fd = bpy.data.lights.new("CoolFill", "AREA")
    fd.shape = "RECTANGLE"
    fd.size = 6.0
    fd.size_y = 4.0
    fd.energy = 65.0
    try:
        fd.use_temperature = True
        fd.temperature = 5500
    except AttributeError:
        fd.color = (0.55, 0.68, 1.0)
    fo = bpy.data.objects.new("CoolFill", fd)
    fo.location = Vector(B((7.0, 7.0, 6.0)))
    fo.rotation_euler = (Vector(B((0, 0, 0))) - fo.location).to_track_quat("-Z", "Y").to_euler()
    pc.objects.link(fo)
    # preview-only flame so the render reads naturally (NOT exported)
    fl = [(0.0, -0.035), (0.022, -0.02), (0.03, 0.01), (0.027, 0.05), (0.018, 0.09), (0.007, 0.13), (0.0, 0.15)]
    v, f = lathe(fl, 24, (-3.05 + 0.02, 1.585, -1.35 + 0.006))
    mb = MB()
    mb.add(v, f, 0)
    fm = bpy.data.materials.new("PreviewFlame")
    fm.use_nodes = True
    nt = fm.node_tree
    for n in list(nt.nodes):
        nt.nodes.remove(n)
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    em = nt.nodes.new("ShaderNodeEmission")
    bb = nt.nodes.new("ShaderNodeBlackbody")
    bb.inputs[0].default_value = 1900
    em.inputs[1].default_value = 25.0
    nt.links.new(bb.outputs[0], em.inputs[0])
    nt.links.new(em.outputs[0], out.inputs[0])
    flame = mb.build("PreviewFlame", [fm], smooth=True, collection="PreviewOnly")
    flame.visible_shadow = False
    flame.visible_diffuse = False
    flame.visible_glossy = True
    w = bpy.data.objects.get("Wick")
    if w:
        w.visible_shadow = False
    # A point light 5 cm above the rim is shadowed by the candle's own rim for every
    # surface lower than ~25 deg below it (the whole journal). A real flame is tall and
    # wraps around; emulate that by not letting the candle body cast shadows.
    c = bpy.data.objects.get("Candle")
    if c:
        c.visible_shadow = False
    # camera
    cd = bpy.data.cameras.new("PreviewCam")
    cd.sensor_fit = "VERTICAL"
    cd.angle_y = math.radians(38)
    cd.clip_start = 0.05
    cd.clip_end = 100
    co = bpy.data.objects.new("PreviewCam", cd)
    co.location = Vector(B((0.1, 5.4, 4.7)))
    target = Vector(B((0.0, 0.1, -0.05)))
    co.rotation_euler = (target - co.location).to_track_quat("-Z", "Y").to_euler()
    pc.objects.link(co)
    sc.camera = co
    sc.render.resolution_x = 1600
    sc.render.resolution_y = 1000
    sc.render.resolution_percentage = 100
    sc.cycles.samples = SAMPLES
    sc.cycles.use_denoising = True
    sc.cycles.max_bounces = 8
    sc.render.image_settings.file_format = "PNG"
    vs = sc.view_settings
    try:
        vs.view_transform = "AgX"
        for look in ("AgX - Medium High Contrast", "Medium High Contrast"):
            try:
                vs.look = look
                break
            except TypeError:
                continue
    except TypeError:
        vs.view_transform = "Filmic"
    vs.exposure = 0.0
    try:  # photographic white balance so 1800 K reads warm, not monochrome orange
        vs.use_white_balance = True
        vs.white_balance_temperature = 3150
        vs.white_balance_tint = -16
    except AttributeError:
        log("no white balance in this build")


# --------------------------------------------------------------------------- export & checks

EXPORT_NAMES = ["Desk", "JournalCover", "PageBlock", "Ribbon", "Chamberstick", "Candle", "Wick", "FlameAnchor",
                "Inkwell", "QuillRest", "Quill", "Props_Books", "Props_PocketWatch", "Props_Letter", "Wall"]


def export_glb(path):
    bpy.ops.object.select_all(action="DESELECT")
    for n in EXPORT_NAMES:
        bpy.data.objects[n].select_set(True)
    props = bpy.ops.export_scene.gltf.get_rna_type().properties.keys()
    kw = dict(filepath=path, export_format="GLB", use_selection=True, export_yup=True, export_apply=True,
              export_cameras=False, export_lights=False, export_animations=False, export_image_format="JPEG",
              export_jpeg_quality=86, export_draco_mesh_compression_enable=False, export_extras=False,
              export_texcoords=True, export_normals=True, export_tangents=False, export_materials="EXPORT",
              export_skins=False, export_morph=False, export_def_bones=False, export_optimize_animation_size=False,
              export_vertex_color="NONE", export_all_vertex_colors=False, export_attributes=False)
    kw = {k: v for k, v in kw.items() if k in props or k == "filepath"}
    bpy.ops.export_scene.gltf(**kw)
    log("exported", path, os.path.getsize(path) / 1e6, "MB")


def tri_count():
    dg = bpy.context.evaluated_depsgraph_get()
    total = 0
    per = {}
    for n in EXPORT_NAMES:
        ob = bpy.data.objects[n]
        if ob.type != "MESH":
            continue
        me = ob.evaluated_get(dg).to_mesh()
        me.calc_loop_triangles()
        per[n] = len(me.loop_triangles)
        total += per[n]
        ob.evaluated_get(dg).to_mesh_clear()
    return total, per


def check_pageblock(ob):
    """Max |page curve - PageBlock top| over the top vertices with |x| >= 0.02."""
    worst = 0.0
    for v in ob.data.vertices:
        x3, y3 = v.co.x, v.co.z
        if abs(x3) >= 0.02 and y3 > 0.065:
            worst = max(worst, abs(page_height(x3) - y3))
    return worst


# --------------------------------------------------------------------------- main

def main():
    reset_scene()
    desk = build_desk()
    cover = build_cover()
    pb = build_pageblock()
    ribbon = build_ribbon()
    stick = build_chamberstick()
    candle = build_candle()
    wick = build_wick()
    add_empty("FlameAnchor", (-3.05, 1.60, -1.35))
    ink = build_inkwell()
    add_empty("QuillRest", (2.95, 0.42, 0.55))
    quill = build_quill()
    books = build_books()
    watch = build_watch()
    letter = build_letter()
    wall = build_wall()

    log("Texturing")
    hide_for_ao = [quill]
    for ob in (stick, candle, ink, books, watch, letter):
        smart_uv(ob, angle=55 if ob is not books else 50, margin=0.008)
    desk_textures(desk, hide_for_ao + [wall])
    cover_textures(cover, hide_for_ao)
    pageblock_textures(pb)
    brass = dict(kind="brass", color=(0.77, 0.65, 0.39), bump=("noise", 90.0, 0.08, 0.01))
    finish_generic(stick, TS(1024), [brass], ao_dist=0.25, hide=hide_for_ao)
    wax_r = dict(kind="wax", color=(0.93, 0.86, 0.69), rough=0.45, bump=("noise", 40.0, 0.12, 0.01))
    pool_r = dict(kind="wax", color=(0.95, 0.85, 0.62), rough=0.08, bump=None)
    finish_generic(candle, TS(1024), [wax_r, pool_r], ao_dist=0.12, hide=hide_for_ao + [wick], sss=0.08,
                   extra=dict(sss_radius=(1.0, 0.75, 0.4)))
    finish_generic(ink, TS(1024), [dict(kind="brass", color=(0.77, 0.65, 0.39), bump=("noise", 90.0, 0.08, 0.01)),
                                   dict(kind="glass", color=(0.028, 0.05, 0.045), rough=0.03),
                                   dict(kind="plain", color=(0.004, 0.004, 0.007), rough=0.03, var=0.0, ao_tint=0.0)],
                   ao_dist=0.15, hide=hide_for_ao)
    leather_bump = ("voronoi", 260.0, 0.25, 0.004)
    finish_generic(books, TS(1024), [
        dict(kind="leather", color=(0.34, 0.085, 0.07), worn=(0.52, 0.27, 0.18), bump=leather_bump),
        dict(kind="leather", color=(0.29, 0.17, 0.095), worn=(0.48, 0.34, 0.22), bump=leather_bump),
        dict(kind="leather", color=(0.085, 0.13, 0.11), worn=(0.30, 0.30, 0.24), bump=leather_bump),
        dict(kind="paper", color=(0.84, 0.77, 0.62), lines=1.0, bump=("wave", 80.0, 0.3, 0.004)),
        dict(kind="gilt", color=(0.80, 0.61, 0.30), bump=("noise", 120.0, 0.1, 0.004))], ao_dist=0.3, hide=hide_for_ao)
    # watch: only slot 0 (gold) gets baked; dial/crystal keep their own materials
    finish_watch(watch)
    finish_generic(letter, TS(1024), [dict(kind="paper", color=(0.88, 0.82, 0.68), lines=0.0, bump=("noise", 30.0, 0.08, 0.004)),
                                      dict(kind="plain", color=(0.46, 0.05, 0.05), rough=0.32, var=0.12, ao_tint=0.5,
                                           bump=("noise", 60.0, 0.15, 0.003))],
                   ao_dist=0.1, hide=hide_for_ao, extra=dict(double_sided=True))

    pb_err = check_pageblock(pb)
    log(f"PageBlock top vs curve: max |delta| = {pb_err:.4f}")
    total, per = tri_count()
    log("triangles", total, per)

    if DO_EXPORT:
        export_glb(os.path.join(MODELDIR, "desk.glb"))
    setup_preview()
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(ROOT, "build", "desk.blend"))
    if DO_RENDER:
        sc = bpy.context.scene
        sc.render.filepath = os.path.join(MODELDIR, "preview_quick.png" if QUICK else "preview.png")
        log("rendering", SAMPLES, "samples")
        bpy.ops.render.render(write_still=True)
        log("render done")


def finish_watch(ob):
    """Bake the gold case/chain into textures; keep the dial and crystal materials."""
    size = TS(512)
    dial_m = ob.data.materials[1]
    crys_m = ob.data.materials[2]
    w = h = size
    log("  texturing watch case")
    ids = bake_ids(ob, w, h)
    A = bake_channels_a(ob, w, h)
    Bc = bake_channels_b(ob, w, h)
    ao = bake_ao(ob, w, h, distance=0.08)
    nrm = bake_bump_normal(ob, w, h, [("noise", 120.0, 0.05, 0.003), None, None])
    r = dict(kind="brass", color=(0.86, 0.67, 0.38), rough=0.2, tarnish=(0.35, 0.25, 0.12), tarnish_amt=0.6)
    c, ro, me = compose(r, A[..., 0], A[..., 1], A[..., 2], Bc[..., 0], Bc[..., 1], Bc[..., 2], ao)
    cimg = save_image(c, "Props_PocketWatch_color")
    oimg = save_image(np.dstack([ao, ro, me]), "Props_PocketWatch_orm", colorspace="Non-Color")
    nimg = save_image(nrm, "Props_PocketWatch_normal", colorspace="Non-Color")
    gold = pbr_material("Props_PocketWatch_gold", color=cimg, orm=oimg, normal=nimg)
    ob.data.materials[0] = gold
    # the dial keeps its planar UV map: smart_uv overwrote it, so rebuild dial UVs
    me_ = ob.data
    bd = np.array(WATCH_DIR)
    ux = norm(np.array([-bd[2], 0, bd[0]]))
    uvl = me_.uv_layers[0].data
    for p in me_.polygons:
        if p.material_index == 1:
            for li in p.loop_indices:
                co = me_.vertices[me_.loops[li].vertex_index].co
                d = np.array([co.x, co.z, -co.y]) - np.array(WATCH)
                uvl[li].uv = (0.5 + float(np.dot(d, ux)) / 0.52, 0.5 + float(np.dot(d, bd)) / 0.52)


if __name__ == "__main__":
    main()
