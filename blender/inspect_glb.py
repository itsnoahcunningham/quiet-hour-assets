"""Check models/desk.glb against the three.js r128 delivery limits (plain python3)."""
import json, struct, sys, os

path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "..", "models", "desk.glb")
data = open(path, "rb").read()
magic, ver, length = struct.unpack_from("<III", data, 0)
assert magic == 0x46546C67 and ver == 2
jlen, jtype = struct.unpack_from("<II", data, 12)
gltf = json.loads(data[20:20 + jlen])
bin_off = 20 + jlen + 8
binbuf = data[bin_off:]

ok = True
def check(cond, msg):
    global ok
    print(("  OK   " if cond else "  FAIL ") + msg)
    ok &= bool(cond)

size_mb = len(data) / 1e6
print(f"{path}: {size_mb:.2f} MB")
check(size_mb <= 6.0, f"file size {size_mb:.2f} MB <= 6 MB")
check(not gltf.get("extensionsRequired"), f"extensionsRequired: {gltf.get('extensionsRequired')}")
print("  extensionsUsed:", gltf.get("extensionsUsed"))
for k in ("animations", "cameras", "skins"):
    check(not gltf.get(k), f"no {k}")
check("KHR_lights_punctual" not in (gltf.get("extensionsUsed") or []), "no lights")
check("KHR_draco_mesh_compression" not in (gltf.get("extensionsUsed") or []), "no Draco")

acc = gltf["accessors"]
tris = 0
per = {}
for node in gltf["nodes"]:
    if "mesh" not in node:
        continue
    m = gltf["meshes"][node["mesh"]]
    t = 0
    for p in m["primitives"]:
        if p.get("mode", 4) != 4:
            continue
        t += (acc[p["indices"]]["count"] if "indices" in p else acc[p["attributes"]["POSITION"]]["count"]) // 3
    per[node["name"]] = t
    tris += t
check(tris <= 150000, f"triangles {tris} <= 150000")

names = {n["name"]: n for n in gltf["nodes"]}
need = ["JournalCover", "PageBlock", "Ribbon", "Chamberstick", "Candle", "Wick", "FlameAnchor", "Inkwell",
        "QuillRest", "Quill", "Desk"]
for n in need:
    check(n in names, f"node {n}")
for n, nd in names.items():
    has_xf = any(k in nd for k in ("rotation", "scale", "matrix"))
    if n == "Quill":
        print(f"  info Quill: translation={nd.get('translation')} rotation={nd.get('rotation')} scale={nd.get('scale')}")
        check("scale" not in nd, "Quill has unit scale")
    elif "mesh" in nd:
        check(not has_xf and "translation" not in nd, f"{n}: identity transform")
    else:
        print(f"  info empty {n}: translation={nd.get('translation')}")
for top in gltf["scenes"][0]["nodes"]:
    pass
check(all("children" not in n for n in gltf["nodes"]), "no parenting")

def approx(a, b, tol=1e-3):
    return all(abs(x - y) <= tol for x, y in zip(a, b))
check(approx(names["FlameAnchor"].get("translation", [0, 0, 0]), [-3.05, 1.60, -1.35]), "FlameAnchor position")
check(approx(names["QuillRest"].get("translation", [0, 0, 0]), [2.95, 0.42, 0.55]), "QuillRest position")

for i, img in enumerate(gltf.get("images", [])):
    bv = gltf["bufferViews"][img["bufferView"]]
    blob = binbuf[bv.get("byteOffset", 0): bv.get("byteOffset", 0) + bv["byteLength"]]
    if img["mimeType"] == "image/png":
        w, h = struct.unpack(">II", blob[16:24])
    else:
        j = 2
        w = h = None
        while j < len(blob):
            mk = blob[j + 1]
            ln = struct.unpack(">H", blob[j + 2:j + 4])[0]
            if mk in (0xC0, 0xC1, 0xC2):
                h, w = struct.unpack(">HH", blob[j + 5:j + 9])
                break
            j += 2 + ln
    print(f"  img {img.get('name','?'):32s} {img['mimeType']:10s} {w}x{h} {bv['byteLength']/1024:7.0f} KB")
    check(max(w, h) <= 2048, f"{img.get('name')} <= 2048 px")
for m in gltf["materials"]:
    print(f"  mat {m['name']:28s} alpha={m.get('alphaMode','OPAQUE'):6s} doubleSided={m.get('doubleSided', False)} "
          f"occl={'occlusionTexture' in m} normal={'normalTexture' in m} ext={list(m.get('extensions', {}).keys())}")
print("  triangles per node:", per)
print("RESULT:", "PASS" if ok else "FAIL")
