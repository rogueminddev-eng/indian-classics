"""Polygonise the Tata Nexon field into named parts for BlenderCLI.

python3 mesh.py OUT_DIR [voxel_m]

Writes one .npz per part (vertices, faces, per-vertex material ids), an
anchors.json of surface points used to place trim, and ground.png, a soft
contact shadow derived from the same field.
"""
import json
import sys
import time
from pathlib import Path

from concurrent.futures import ThreadPoolExecutor
import numpy as np
from scipy.ndimage import gaussian_filter
from skimage.measure import marching_cubes
import imageio.v3 as iio

import field as F

out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
H = float(sys.argv[2]) if len(sys.argv) > 2 else .005

PAINT, TRIM, SEAL, CHROME, BLACK, GLASS, PANEL = range(7)      # PANEL: the charcoal plastic of the bumper
AMBER, CLEAR, RED, DARK, UNDER, TOP, GREY, GLOSS = 7, 8, 9, 10, 11, 12, 13, 14
POOL = ThreadPoolExecutor(3)      # numpy lets go of the lock while it works


def sample(fn, lo, hi, reach=.030):
    """Values on the grid. A look at every sixth point first shows where the surface can be; only the points
    within reach of it are worked out in full, the rest keep the rough value (its sign is all that matters)."""
    xs, ys, zs = (np.arange(a, b + H, H) for a, b in zip(lo, hi))
    shape = len(xs), len(ys), len(zs)
    if max(shape) < 60:
        Y, Z = ys[None, :, None], zs[None, None, :]
        return np.asarray(np.broadcast_to(fn(xs[:, None, None], Y, Z), shape), np.float32), np.array([xs[0], ys[0], zs[0]])
    K = 6
    cx, cy, cz = (np.arange(0, n + K, K) * H + a[0] for n, a in zip(shape, (xs, ys, zs)))
    rough = np.empty((len(cx), len(cy), len(cz)), np.float32)

    def plane(i):
        rough[i:i + 6] = fn(cx[i:i + 6, None, None], cy[None, :, None], cz[None, None, :])
    list(POOL.map(plane, range(0, len(cx), 6)))
    near = np.abs(rough) < reach + K * H * .87
    sign = rough < 0
    for ax in range(3):                         # and wherever neighbours differ in sign
        d = np.diff(sign, axis=ax)
        a, b = [slice(None)] * 3, [slice(None)] * 3
        a[ax], b[ax] = slice(0, -1), slice(1, None)
        near[tuple(a)] |= d
        near[tuple(b)] |= d
    cell = near[:-1] | near[1:]
    cell = cell[:, :-1] | cell[:, 1:]
    cell = cell[:, :, :-1] | cell[:, :, 1:]
    iy, iz = np.arange(shape[1]) // K, np.arange(shape[2]) // K
    vol = np.empty(shape, np.float32)

    def slab(i):
        for k in range(i, min(i + K, shape[0])):
            vol[k] = rough[k // K][np.ix_(iy, iz)]
        c = cell[i // K][np.ix_(iy, iz)]
        q, r = np.nonzero(c)
        n = min(i + K, shape[0]) - i
        if len(q):
            x = np.repeat(xs[i:i + n], len(q))
            v = fn(x, np.tile(ys[q], n), np.tile(zs[r], n)).reshape(n, -1)
            for k in range(n):
                vol[i + k][q, r] = v[k]
    list(POOL.map(slab, range(0, shape[0], K)))
    return vol, np.array([xs[0], ys[0], zs[0]])


def chunked(fn, p, n=200000):
    return np.concatenate(list(POOL.map(lambda i: fn(p[i:i + n, 0], p[i:i + n, 1], p[i:i + n, 2]), range(0, len(p), n))))


def normals(fn, v, e=.0012):
    """Exact surface normals from the field's gradient, so the paint shades as one
    smooth surface however the mesh is later thinned out."""
    g = np.stack([chunked(fn, v + d) - chunked(fn, v - d) for d in np.eye(3) * e], 1)
    return (g / (np.linalg.norm(g, axis=1, keepdims=True) + 1e-12)).astype(np.float32)


def split_boundaries(v, f, classify, iters=8):
    """Cut the triangles along the borders between materials. Each edge whose ends
    differ gets a new vertex where the class actually changes (found by bisection),
    and its triangles are split there, so trim bands, seals and shut lines have
    clean edges instead of a staircase of whole voxel-sized triangles."""
    m = classify(v[:, 0], v[:, 1], v[:, 2])
    nf, nv = len(f), len(v)
    E = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    Es = np.sort(E, 1)
    mixed = m[Es[:, 0]] != m[Es[:, 1]]
    key = Es[:, 0].astype(np.int64) * nv + Es[:, 1]
    uk, inv = np.unique(key[mixed], return_inverse=True)
    i0, i1 = uk // nv, uk % nv
    a, b = np.zeros(len(uk)), np.ones(len(uk))
    for _ in range(iters):
        t = (a + b) / 2
        q = v[i0] + t[:, None] * (v[i1] - v[i0])
        same = classify(q[:, 0], q[:, 1], q[:, 2]) == m[i0]
        a, b = np.where(same, t, a), np.where(same, b, t)
    t = np.clip((a + b) / 2, .04, .96)
    nvert = (v[i0] + t[:, None] * (v[i1] - v[i0])).astype(np.float32)
    split = np.full(len(E), -1, np.int64)
    split[mixed] = nv + inv
    split = split.reshape(3, nf).T                     # per face: edges ab, bc, ca
    v = np.concatenate([v, nvert])
    m = np.concatenate([m, m[i0]])
    k = (split >= 0).sum(1)
    out_f = [f[k == 0]]
    out_c = [m[f[k == 0, 0]]]
    new = []
    # Two cut edges: the lone corner L between them, then the quad left behind.
    for lone, (e1, e2) in enumerate(((0, 2), (1, 0), (2, 1))):
        sel = (k == 2) & (split[:, e1] >= 0) & (split[:, e2] >= 0)
        if not sel.any():
            continue
        L, N1, N2 = f[sel, lone], f[sel, (lone + 1) % 3], f[sel, (lone + 2) % 3]
        P, Q = split[sel, e1], split[sel, e2]
        new.append(np.stack([L, P, Q], 1))
        diag = np.linalg.norm(v[P] - v[N2], axis=1) < np.linalg.norm(v[Q] - v[N1], axis=1)
        new.append(np.where(diag[:, None], np.stack([P, N1, N2], 1), np.stack([P, N1, Q], 1)))
        new.append(np.where(diag[:, None], np.stack([P, N2, Q], 1), np.stack([Q, N1, N2], 1)))
    sel = k == 3
    if sel.any():
        A, B, C = f[sel].T
        sab, sbc, sca = split[sel].T
        new += [np.stack(t, 1) for t in ((A, sab, sca), (B, sbc, sab), (C, sca, sbc), (sab, sbc, sca))]
    if new:
        new = np.concatenate(new)
        c = v[new].mean(1)
        out_f.append(new)
        out_c.append(classify(c[:, 0], c[:, 1], c[:, 2]))
    return v, np.concatenate(out_f), m, np.concatenate(out_c)


def polygonise(name, fn, lo, hi, classify, split=True):
    t = time.time()
    vol, origin = sample(fn, lo, hi)
    # Pad so every part closes even where it touches the box.
    vol = np.pad(vol, 1, constant_values=1)
    origin = origin - H
    v, f, _, _ = marching_cubes(vol, 0, spacing=(H, H, H), gradient_direction='ascent')
    v = (v + origin).astype(np.float32)
    f = f[:, ::-1].copy()  # skimage winds clockwise; glTF expects outward, counter-clockwise faces
    if split:
        v, f, mat, fm = split_boundaries(v, f, classify)
    else:
        mat = classify(v[:, 0], v[:, 1], v[:, 2])
        fm = mat[f[:, 0]]
    np.savez_compressed(out / f'{name}.npz', v=v, f=f.astype(np.int32), m=mat.astype(np.uint8),
                        fm=fm.astype(np.uint8), n=normals(fn, v))
    print(f'{name}: {len(v)} verts {len(f)} tris {time.time() - t:.1f}s', flush=True)


def sheet(name, region, lo, hi):
    """Glass as one smooth sheet: the mid-shell iso-surface clipped to the openings."""
    t = time.time()
    fn = lambda x, y, z: F.outer(x, y, z) + .0075
    vol, origin = sample(fn, lo, hi)
    v, f, _, _ = marching_cubes(vol, 0, spacing=(H, H, H), gradient_direction='ascent')
    v = (v + origin).astype(np.float32)
    f = f[:, ::-1].copy()  # skimage winds clockwise; glTF expects outward, counter-clockwise faces
    c = v[f].mean(1)
    keep = region(c[:, 0], c[:, 1], c[:, 2]) < 0
    f = f[keep]
    used, f = np.unique(f, return_inverse=True)
    v, f = v[used], f.reshape(-1, 3)
    np.savez_compressed(out / f'{name}.npz', v=v, f=f.astype(np.int32), m=np.full(len(v), GLASS, np.uint8),
                        fm=np.full(len(f), GLASS, np.uint8), n=normals(fn, v))
    print(f'{name}: {len(v)} verts {len(f)} tris {time.time() - t:.1f}s', flush=True)


def patch(name, offset, region, lo, hi, classify):
    """A lens lying on the uncut skin: the iso-surface `offset` below it, cut cleanly to a region."""
    t = time.time()
    fn = lambda x, y, z: F.outer(x, y, z) + offset
    vol, origin = sample(fn, lo, hi)
    v, f, _, _ = marching_cubes(vol, 0, spacing=(H, H, H), gradient_direction='ascent')
    v = (v + origin).astype(np.float32)
    f = f[:, ::-1].copy()
    full = lambda x, y, z: np.where(region(x, y, z) < 0, classify(x, y, z), 255)
    v, f, m, fm = split_boundaries(v, f, full)
    f, fm = f[fm != 255], fm[fm != 255]
    used, f = np.unique(f, return_inverse=True)
    v, f = v[used], f.reshape(-1, 3)
    np.savez_compressed(out / f'{name}.npz', v=v, f=f.astype(np.int32), m=m[used].astype(np.uint8), fm=fm.astype(np.uint8), n=normals(fn, v))
    print(f'{name}: {len(v)} verts {len(f)} tris {time.time() - t:.1f}s', flush=True)


def skin(x, y, z):
    m = np.full(x.shape, PAINT)
    so = F.outer(x, y, z)
    inner = so < -F.SHELL * .5 - .006
    ay = np.abs(y)
    front, back = x > 1.33, x < -1.33
    t = .0016
    # The black upper body, the bar across the nose, the band across the tail and the plastic low down.
    m[F.black_top_sd(x, y, z) < 0] = TOP
    low = z < .86
    dark = front & low & (F.dark_front_sd(x, y, z) < .0015) | back & low & (F.dark_rear_sd(x, y, z) < .0015)
    dark |= (ay > .62) & (F.clad_sd(x, y, z) < .0025)
    dark |= (ay > .55) & (z < F.sill_z(x)) & (np.abs(x) < 1.1)
    m[dark] = PANEL
    m[front & low & (F.fang_sd(x, y, z) < -.0015)] = PAINT
    # Every gloss-black area has a matte rim over its fold: a glossy one mirrors the sky in small bright teeth.
    strip = np.where((ay > .70) & (np.abs(x) < 1.1) & (z < .62), F.insert_sd(x, y, z), 1.)
    m[strip < .0046] = GLOSS
    m[np.abs(strip) < .0046] = SEAL
    bar, band, tail = F.panel_sd(x, y, z), F.band_sd(x, y, z), F.tail_sd(x, y, z)
    m[back & (z < 1.18) & (z > .85) & (band < .0030)] = GLOSS
    m[back & (z < 1.18) & (z > .85) & (np.abs(band) < .0030)] = SEAL
    m[front & (z > .82) & (bar < .0036)] = GLOSS
    m[front & (z > .82) & (np.abs(bar) < .0036)] = SEAL
    m[(ay > .60) & (x > 1.38) & (z < .93) & (z > .74) & (np.abs(F.seam_front(x, z)) < t) & ~dark & (F.pod_sd(x, y, z) > .004)] = SEAL
    m[(ay > .60) & (x < -1.40) & (z < 1.0) & (z > .72) & (np.abs(F.seam_rear(x, z)) < t) & ~dark & (tail > .003)] = SEAL
    m[back & (z > .85) & (tail > -.0014) & (tail < .0030)] = SEAL
    dlo = F.side_cut(x, y, z, F.DLO)
    m[dlo < .0036] = GLOSS
    m[(np.abs(dlo) < .0036) | (dlo < 0) & (F.side_windows(x, y, z) < .0042)] = SEAL
    m[F.screen_edge(x, y, z) < .0032] = DARK        # printed black border of the bonded glass
    m[(F.screen_edge(x, y, z) < .0032) & (x > F.cowl_x(y) - .115)] = SEAL
    pane = F.backlight_edge(x, y, z)
    m[pane < .0036] = GLOSS
    m[np.abs(pane) < .0036] = SEAL
    m[back & low & (F.groove_sd(x, y, z) < 0)] = BLACK
    deep = so < -.0095
    pod = F.pod_sd(x, y, z)
    m[front & low & (pod < .0025)] = PANEL
    m[front & low & deep & ((F.open_up_sd(x, y, z) < .004) | (F.open_low_sd(x, y, z) < .004))] = BLACK
    m[(x > .95) & (z > .72) & (so < -.0012) & (np.abs(F.bonnet_region(x, y, z)) < .0045)] = SEAL        # the dark shut line
    m[back & low & (F.pod_rear_sd(x, y, z) < .0025)] = PANEL
    gap = (so < -.0014) & (so > -.012)            # shut lines read as thin dark lines, not as bright edges
    for ol in (F.FRONT_DOOR, F.REAR_DOOR):
        m[gap & (ay > .40) & (np.abs(F.rounded(x, z, *ol)) < .0055)] = SEAL
    m[gap & back & (np.abs(F.tailgate_region(x, y, z)) < .0055)] = SEAL
    m[F.wheelhouse(x, y, z) > -.007] = BLACK
    m[(z < .30) & (np.abs(x) < 1.0) & (ay < .80)] = BLACK
    hole = front & ((bar < .010) | (pod < .010) | (F.open_up_sd(x, y, z) < .010) | (F.open_low_sd(x, y, z) < .010)) | back & ((tail < .010) | (F.pod_rear_sd(x, y, z) < .010) | (F.plate_bay_sd(x, y, z) < .010))
    rim = inner & ~hole
    for hx, hz in F.HANDLES:                      # the finger bowls behind the door handles keep the paint
        rim &= ~((ay > .6) & (so > -.026) & (np.hypot((x - hx) / .098, (z - hz + .07 * (x - hx)) / .048) < 1))
    m[rim] = TRIM
    m[rim & (x > .95) & (z < 1.10)] = PAINT       # under the bonnet
    # Both walls of every gap are dark right through the panel, so no lit edge shows in it.
    for ol in (F.FRONT_DOOR, F.REAR_DOOR):
        m[(so < -.0014) & (so > -.034) & (ay > .40) & (np.abs(F.rounded(x, z, *ol)) < .0075)] = SEAL
    m[(so < -.0012) & (so > -.034) & (x > .95) & (z > .72) & (np.abs(F.bonnet_region(x, y, z)) < .0075)] = SEAL
    m[(so < -.0014) & (so > -.034) & back & (np.abs(F.tailgate_region(x, y, z)) < .0075)] = SEAL
    return m


ONLY = set(sys.argv[3].split(',')) if len(sys.argv) > 3 else None


def want(k):
    return ONLY is None or k in ONLY


box_lo, box_hi = (-2.06, -.925, .16), (2.06, .925, 1.64)
if want('body'):
    polygonise('Body', F.body, box_lo, box_hi, skin)

if want('lids'):
    polygonise('Bonnet', F.lid('Bonnet'), (.98, -.82, F.BONNET_LOW - .01), (2.05, .82, 1.16), skin)
    polygonise('Tailgate', F.lid('Tailgate'), (-2.06, -.72, F.GATE_LOW - .03), (-1.33, .72, 1.62), skin)

# Lit parts of the tail lamps, frame 12, and the line across the tailgate, frame 15.
BARS_OUT = [[(1017.9, 313.4), (1046, 318.6), (1062, 321.4), (1080, 323.8), (1080, 326.8), (1062, 325.2), (1049.6, 323.4), (1020.6, 319.6)],
            [(1022.5, 336.6), (1051, 332), (1068, 328.8), (1080, 327.6), (1068, 331.4), (1051, 336.6), (1021.5, 342.8)]]
LINE = [(990, 329), (860, 329), (845, 325.5), (826, 321), (826, 326), (845, 330), (860, 331.2), (990, 331.2)]
_polys = [F.outline(p, .3) for p in BARS_OUT]
_line = F.outline(LINE, .3)


def lit(x, y, z):
    """Negative inside the red light bars."""
    u, v, k = F.shot(12, x, y, z)
    d = np.minimum(*[F.rounded(u, v, *p) for p in _polys])
    d = np.where(np.abs(y) > .36, d, 9)
    u, v, _ = F.shot(15, x, y, z)
    return np.minimum(d, np.where(np.abs(y) < .60, F.rounded(u, v, *_line), 9)) * k


def tail_region(x, y, z):
    """The whole lamp: the outer unit, and the strip that runs on across the tailgate."""
    u, v, k = F.shot(15, x, y, z)
    strip = np.maximum(F.rounded(u, v, *F.outline([(990, 324), (850, 322), (826, 316), (826, 342), (858, 341.4), (990, 341.4)], .5)) * k, np.abs(y) - .62)
    return np.minimum(F.tail_sd(x, y, z), np.maximum(strip, x + 1.35))


tail_mat = lambda x, y, z: np.where(lit(x, y, z) < 0, RED, DARK)


def fixed_glass(x, y, z):
    g = np.maximum(F.windows(x, y, z) - .003, -1.45 - x)      # the rear window lifts with the tailgate
    for outline, sign in F.DOORS.values():
        g = np.maximum(g, F.GAP - F.door_region(x, y, z, outline, sign))
    return g


glass_mat = lambda x, y, z: np.full(x.shape, GLASS)
if want('glass'):
    patch('Glass', .0075, fixed_glass, (-1.27, -.80, .95), (1.36, .80, 1.60), glass_mat)
    patch('Tailgate glass', .0075, lambda x, y, z: F.backlight_cut(x, y, z) - .003, (-2.0, -.72, 1.04), (-1.40, .72, 1.42), glass_mat)
for name, (ol, sign) in F.DOORS.items():
    if not want(name[-2:]):
        continue
    xs = [p[0] for p in ol[0]]
    ylo, yhi = (.3, .925) if sign > 0 else (-.925, -.3)
    lo, hi = (min(xs) - .05, ylo, .30), (max(xs) + .05, yhi, 1.56)
    polygonise(name, F.door(name), lo, hi, skin)
    patch(name + ' glass', .0075, lambda x, y, z, o=ol, s=sign: np.maximum(
        F.side_windows(x, y, z) - .003, F.door_region(x, y, z, o, s) + F.GAP), lo, hi, glass_mat)

if want('lamps'):
    flat = lambda k: (lambda x, y, z: np.full(x.shape, k))
    for s, sy in (('L', 1), ('R', -1)):
        ys = (.28, .92) if sy > 0 else (-.92, -.28)
        side_ = lambda fn, sy=sy: (lambda x, y, z: np.maximum(fn(x, y, z), -sy * y))
        lo, hi = (1.45, ys[0], .84), (2.05, ys[1], 1.02)
        patch('Headlamp lens ' + s, .0008, lambda x, y, z: F.headlamp_sd(x, y, z) + .0010, lo, hi, flat(GLASS))
        patch('Headlamp DRL ' + s, .0035, F.drl_sd, lo, hi, flat(CLEAR))
        lo, hi = (1.60, ys[0], .56), (2.03, ys[1], .86)
        patch('Projector lens ' + s, .0035, lambda x, y, z: F.head_sd(x, y, z), lo, hi, flat(GLASS))
        rl, rh = (-2.05, ys[0], .84), (-1.50, ys[1], 1.18)
        off = F.gate_side
        patch('Tail lamp ' + s, .0006, lambda x, y, z: np.maximum(F.tail_sd(x, y, z) + .0025, .0040 - off(x, y, z)), rl, rh, tail_mat)
        patch('Tail lamp gate ' + s, .0006, side_(lambda x, y, z: np.maximum(tail_region(x, y, z) + .0015, np.maximum(off(x, y, z) + .0060, np.abs(y) - .625))), (-2.05, -.01 if sy > 0 else -.72, .84), (-1.50, .72 if sy > 0 else .01, 1.18), tail_mat)
        rl, rh = (-2.03, ys[0], .30), (-1.45, ys[1], .84)
        patch('Reflector ' + s, .0045, F.unit_red_sd, rl, rh, flat(RED))
        patch('Rear bumper lamp ' + s, .0045, F.unit_clear_sd, rl, rh, flat(CLEAR))
# Wheel: a machined face with five slim spokes that sweep into the rim, traced on the side-on frame about its hub.
# Local axes: u to the right as seen from outside, v up, w outwards along the axle. One traced unit is 1/265 of the rim.
PX = .2115 / 265
BRIGHT = [(-9, 262), (-9, 236), (-32, 196), (-135, 206), (-150, 192), (-236, 96), (-262, 75), (-330, 100), (-330, 330), (-9, 330)]
HOLE = [(-40, 176), (-118, 184), (-134, 172), (-172, 104), (-160, 90), (-62, 90), (-40, 112)]
SPOKE = [(8.5, 330), (-8.5, 330), (-7, 34), (7, 34)]
_sc = lambda q: np.array(q, float) * PX
FLANGE = .0890


def wheel_plan(u, v, pts, r=.002):
    d = None
    o = F.outline(_sc(pts), r)
    for k in range(5):
        c, s = np.cos(2 * np.pi * k / 5), np.sin(2 * np.pi * k / 5)
        q = F.rounded(u * c - v * s, u * s + v * c, *o)
        d = q if d is None else np.minimum(d, q)
    return d


def wheel_face(r):
    return .0800 + .0090 * F.sstep(.03, .20, r)


def wheel_bright(u, v):
    r = np.hypot(u, v)
    return np.minimum(np.minimum(wheel_plan(u, v, BRIGHT), wheel_plan(u, v, SPOKE, .001)), 250 * PX - r)


def wheel(u, v, w):
    r = np.hypot(u, v)
    down = wheel_face(r) - w                                      # depth below the machined face
    b, hole = wheel_bright(u, v), wheel_plan(u, v, HOLE, .005)
    top = .017 * F.sstep(0, .020, b) * F.sstep(.030, .055, r) + .0025 * F.sstep(0, .0012, b)          # the black flanks fall away from the bright edges
    f = F.smax(top - down, down - (.046 - .012 * F.sstep(.05, .20, r)), .003) * .62
    f = F.smax(f, -(hole + np.clip(down, 0, .04) * .22), .0025)      # openings narrow as they go in
    f = np.maximum(f, r - .2085)
    for a in range(5):
        t = np.radians(117 + 72 * a)
        bolt = np.hypot(u - .0590 * np.cos(t), v - .0590 * np.sin(t)) - .0135
        f = F.smax(f, -np.maximum(bolt, down - .026), .002)
    return f


def wheel_mat(u, v, w):
    r = np.hypot(u, v)
    m = np.full(u.shape, BLACK)
    m[(wheel_bright(u, v) < 0) & (wheel_face(r) - w < .0030)] = CHROME
    return m


if want('wheel'):
    keep, H = H, .0016
    polygonise('Wheel', wheel, (-.212, -.212, .025), (.212, .212, .094), wheel_mat)
    H = keep
if not want('anchors'):
    sys.exit()

O = F.outer


def normal(p, fn=O, e=.003):
    x, y, z = p
    g = np.array([fn(x + e, y, z) - fn(x - e, y, z), fn(x, y + e, z) - fn(x, y - e, z), fn(x, y, z + e) - fn(x, y, z - e)], float).ravel()
    return (g / np.linalg.norm(g)).round(4).tolist()


def on(start, d, length=1.2):
    p = F.surface(O, start, d, length=length, steps=240)
    return [float(v) for v in p] + normal(p)


side = lambda x, z: on((x, 1.0, z), (0, -1, 0))
ahead = lambda y, z: on((2.2, y, z), (-1, 0, 0))
behind = lambda y, z: on((-2.1, y, z), (1, 0, 0))
above = lambda x, y: on((x, y, 2.0), (0, 0, -1))


def px(frame, pts, depth=0.):
    """Points traced on a turntable frame, with skin normals, on the left side."""
    return [p.tolist() + normal(p) for p in F.lift(frame, pts, depth, O)]


def between(a, b, n):
    return [(a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t) for t in np.linspace(0, 1, n)]


def flap():
    pts, r = F.FUEL
    c, h = np.mean(pts, 0), (np.max(pts, 0) - np.min(pts, 0)) / 2 + r
    t = np.linspace(0, 2 * np.pi, 96, endpoint=False)
    sq = lambda v: np.sign(v) * np.abs(v) ** .30
    q = np.stack([c[0] + h[0] * sq(np.cos(t)), c[1] + h[1] * sq(np.sin(t))], 1)
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(np.r_[q, q[:1]], axis=0), axis=1))]
    u = np.linspace(0, d[-1], 96, endpoint=False)
    return [side(float(np.interp(a, d, np.r_[q[:, 0], q[0, 0]])), float(np.interp(a, d, np.r_[q[:, 1], q[0, 1]]))) for a in u]


# The roof rail's middle line: side-on picture rows, at the distance out that frames 12 and 13 show.
RAIL = []
_e, _rt, _up, _fw = F.pose(6)
for u, v, y in ((925, 193, .600), (940, 185.5, .600), (960, 181.5, .598), (1000, 176.5, .592), (1050, 174.5, .586), (1100, 176.5, .580), (1150, 181, .572), (1200, 186, .555), (1225, 190.5, .535), (1237, 196, .515)):
    d = ((u - F.CU) * _rt - (v - F.CV) * _up) / F._F + _fw
    RAIL.append([float(q) for q in _e + d * (y - _e[1]) / d[1]])
mirror15 = lambda q: [(1920 - a, b) for a, b in q]
_o, _c = F.sunroof_outline()
anchors = {
    'flap': flap(),
    'bar_ridge': [px(0, q) for q in ([(744, 312.6), (800, 312.8), (830, 311.6), (850, 309)], )],
    'slats': [[ahead(y, z) for z in (.640, .665, .690, .715)] for y in (.06, .115, .20, .285, .345)],
    'mesh': [[ahead(y, z) for y in np.linspace(-.62, .62, 125)] for z in np.linspace(.36, .76, 21)],
    'skid_front': px(0, [(744, 426), (790, 427.8), (838, 430), (843, 433.4)]),
    'skid_rear': px(15, mirror15([(962, 468.5), (1010, 468.6), (1055, 468.8), (1060, 470.4), (1066, 475), (1074, 482), (1078, 486)])),
    'handle_front': side(*F.HANDLES[0]), 'handle_rear': side(*F.HANDLES[1]), 'lock': side(-.125, F.HANDLES[0][1] - .003),
    'hinge_front': side(.815, .68), 'hinge_rear': side(-.195, .68),
    'mirror': side(.640, 1.060), 'badge': px(33, [(961, 309.5)])[0], 'plate_front': px(33, [(961, 374.5)])[0], 'plate_rear': px(15, [(959, 445)])[0],
    'badge_rear': px(15, [(959, 342)])[0], 'badge_mount': px(15, [(959, 352)])[0], 'name': [behind(y, F.lift(15, [(958, 389.5)])[0, 2]) for y in np.linspace(.119, -.119, 13)], 'stop': px(15, [(959, 250)])[0],
    'wiper': [[above(1.185, .10), above(1.05, -.19)], [above(1.090, .520), above(1.05, .27)]],
    'blade': [[above(x, y) for x, y in zip(np.linspace(a, b, 5), np.linspace(c, d, 5))] for a, b, c, d in ((1.140, .940, .02, -.545), (1.050, 1.140, .545, .13))],
    'fog_front': px(0, [F.FOG_AT], .012)[0], 'projector': px(0, [F.HEAD_AT], .012)[0],
    'cells': [px(0, between((917.5 + 2.4 * k, 295.0 + 2.62 * k), (928.6 + 2.75 * k, 293.2 + 2.25 * k), 4)) for k in range(5)],
    'tail_slats': [px(12, between((1007.6 - .2 * k, 312.4 + 1.62 * k), (1015.8 + .5 * k, 313.2 + 1.55 * k), 4)) for k in range(5)]
    + [px(12, between((1006.6 - .5 * k, 336.6 + 1.7 * k), (1020.2 - .3 * k, 336.2 + 1.6 * k), 4)) for k in range(5)],
    'pod_ledges': [px(0, q, .006) for q in ([(890, 358.8), (921.8, 359)], [(893, 371.4), (922.8, 371.6)], [(899, 380.6), (923, 380.8)], [(906, 389.6), (923, 389.8)], [(913, 398.6), (923.2, 398.8)])],
    'unit_rear': px(12, [(1017, 418)])[0],
    'sensor_front': px(33, [(1033, 357)])[0], 'sensors': [px(15, [(885, 445.5)])[0]],
    'antenna': above(-1.165, 0),
    'sunroof': [[above(*(_c + (q - _c) * s)) for q in _o] for s in np.r_[1., np.linspace(1, .06, 14)[1:]]],
    'rail': RAIL,
}
(out / 'anchors.json').write_text(json.dumps(anchors, indent=1))

# Contact shadow: occupancy below the sills, blurred more the higher it sits.
G = .01
gx, gy = np.arange(-3.4, 3.4, G), np.arange(-1.8, 1.8, G)
shade = np.zeros((len(gy), len(gx)))
yy = gy[:, None]
for z in np.arange(.22, .9, .04):
    occ = (F.solid(gx[None, :], gy[:, None], z) < 0).astype(float)
    shade += gaussian_filter(occ, (z * .55 + .03) / G) * np.exp(-(z - .22) / .28) * .22
for sx in (1, -1):
    for sy in (1, -1):
        tyre = ((np.abs(gx[None, :] - F.AXLES[0 if sx > 0 else 1]) < .15) & (np.abs(gy[:, None] - sy * F.TRACK_Y[0 if sx > 0 else 1]) < .092)).astype(float)
        shade += gaussian_filter(tyre, .05 / G) * .9 + gaussian_filter(tyre, .016 / G) * .6
shade = np.clip(shade, 0, 1)
img = (255 * (1 - shade) ** 1.0).astype(np.uint8)
iio.imwrite(out / 'ground.png', img)
print('ground.png', img.shape)
