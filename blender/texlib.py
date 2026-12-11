"""Small numpy texture toolkit used by build_desk.py (runs inside Blender's Python).

Arrays are indexed [row, col] with row 0 = v = 0 (the bottom of the UV square),
which matches the order of bpy Image.pixels.
"""
import numpy as np

_LAT = {}


def lattice(seed, n=512):
    key = (seed, n)
    if key not in _LAT:
        _LAT[key] = np.random.default_rng(seed).random((n, n)).astype(np.float32)
    return _LAT[key]


def vnoise(x, y, seed=0):
    """Smooth value noise in [0,1] at float coordinates x, y (any shape)."""
    L = lattice(seed)
    n = L.shape[0]
    xf = np.floor(x)
    yf = np.floor(y)
    tx = (x - xf).astype(np.float32)
    ty = (y - yf).astype(np.float32)
    tx = tx * tx * (3 - 2 * tx)
    ty = ty * ty * (3 - 2 * ty)
    xi = xf.astype(np.int64) % n
    yi = yf.astype(np.int64) % n
    xi1 = (xi + 1) % n
    yi1 = (yi + 1) % n
    a = L[yi, xi]
    b = L[yi, xi1]
    c = L[yi1, xi]
    d = L[yi1, xi1]
    ab = a + (b - a) * tx
    cd = c + (d - c) * tx
    return ab + (cd - ab) * ty


def fbm(x, y, seed=0, octaves=5, lac=2.0, gain=0.5):
    s = 0.0
    amp = 1.0
    tot = 0.0
    for o in range(octaves):
        f = lac ** o
        s = s + amp * vnoise(x * f + o * 17.31, y * f - o * 9.17, seed + 101 * o)
        tot += amp
        amp *= gain
    return s / tot


def worley(x, y, seed=0):
    """Return F1, F2 cellular distances (cell size 1)."""
    n = 256
    rng = np.random.default_rng(seed + 7777)
    JX = rng.random((n, n)).astype(np.float32)
    JY = rng.random((n, n)).astype(np.float32)
    xi = np.floor(x).astype(np.int64)
    yi = np.floor(y).astype(np.int64)
    F1 = np.full(x.shape, 9.0, np.float32)
    F2 = np.full(x.shape, 9.0, np.float32)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            cx = xi + dx
            cy = yi + dy
            px = cx + JX[cy % n, cx % n]
            py = cy + JY[cy % n, cx % n]
            d = np.sqrt((x - px) ** 2 + (y - py) ** 2).astype(np.float32)
            F2 = np.minimum(F2, np.maximum(F1, d))
            F1 = np.minimum(F1, d)
    return F1, F2


def smoothstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def mix(a, b, t):
    """Blend colour arrays/tuples a->b by scalar field t."""
    a = np.asarray(a, np.float32)
    b = np.asarray(b, np.float32)
    t = np.asarray(t, np.float32)
    if t.ndim >= 1 and (a.ndim <= 1 or a.shape[-1] in (3, 4)):
        t = t[..., None]
    return a + (b - a) * t


def normal_from_height(h, strength):
    """Tangent-space (OpenGL, +Y = +V) normal map in [0,1] from a height field.
    strength = height units per pixel scale."""
    gy, gx = np.gradient(h.astype(np.float32))
    n = np.dstack([-gx * strength, -gy * strength, np.ones_like(h)])
    n /= np.linalg.norm(n, axis=2, keepdims=True)
    return n * 0.5 + 0.5


def blur(a, r=1):
    """Cheap box blur (repeated) over the first two axes."""
    out = a.astype(np.float32)
    for _ in range(r):
        out = (np.roll(out, 1, 0) + np.roll(out, -1, 0) + out * 2) / 4
        out = (np.roll(out, 1, 1) + np.roll(out, -1, 1) + out * 2) / 4
    return out


def downsample2(a):
    h, w = a.shape[:2]
    return a.reshape(h // 2, 2, w // 2, 2, *a.shape[2:]).mean(axis=(1, 3))


def seg_dist(X, Z, x0, z0, x1, z1):
    dx, dz = x1 - x0, z1 - z0
    L2 = dx * dx + dz * dz + 1e-12
    t = np.clip(((X - x0) * dx + (Z - z0) * dz) / L2, 0, 1)
    return np.sqrt((X - x0 - t * dx) ** 2 + (Z - z0 - t * dz) ** 2)


def sdf_roundrect(X, Z, hx, hz, r):
    qx = np.abs(X) - (hx - r)
    qz = np.abs(Z) - (hz - r)
    out = np.sqrt(np.maximum(qx, 0) ** 2 + np.maximum(qz, 0) ** 2)
    return out + np.minimum(np.maximum(qx, qz), 0) - r
