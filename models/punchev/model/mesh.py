"""Polygonise the Tata Punch EV field into named parts for BlenderCLI.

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
    dark |= (ay > .62) & (np.abs(x) < 1.1) & (z < .75) & (F.door_clad_sd(x, y, z) < .0025)
    dark |= (ay > .55) & (z < F.sill_z(x)) & (np.abs(x) < 1.1)
    m[dark] = PANEL
    m[front & (z < .60) & (np.minimum(F.strip_sd(x, y, z), F.skid_sd(x, y, z)) < 0)] = GREY
    m[back & (z < .70) & (F.skid_rear_sd(x, y, z) < 0)] = GREY
    m[back & low & (F.tray_sd(x, y, z) < .001)] = GREY
    m[front & low & (F.grille_sd(x, y, z) < .0025)] = PANEL
    m[front & (z > .60) & (z < 1.0) & (np.abs(F.lid_line_sd(x, y, z)) < .0014)] = SEAL
    bar, band, tail = F.panel_sd(x, y, z), F.band_sd(x, y, z), F.tail_sd(x, y, z)
    m[back & (z < 1.18) & (z > .85) & (band < .0036)] = GLOSS
    m[back & (z < 1.18) & (z > .85) & (np.abs(band) < .0036)] = SEAL
    m[front & (z > .82) & (bar < .0030)] = GLOSS
    m[front & (z > .82) & (np.abs(bar) < .0030)] = SEAL
    m[(ay > .60) & (x > 1.20) & (z < .955) & (z > .74) & (np.abs(F.seam_front(x, z)) < t) & ~dark & (F.pod_sd(x, y, z) > .004)] = SEAL
    m[(ay > .60) & (x < -1.40) & (z < .92) & (z > .70) & (np.abs(F.seam_rear(x, z)) < t) & ~dark & (tail > .0036)] = SEAL
    m[back & (z > .85) & (tail < .0036)] = GLOSS
    m[back & (z > .85) & (np.abs(tail) < .0036) & (band > -.0036)] = SEAL
    dlo = F.side_cut(x, y, z, F.DLO)
    m[dlo < .0036] = GLOSS
    m[(np.abs(dlo) < .0036) | (dlo < 0) & (F.side_windows(x, y, z) < .0042)] = SEAL
    m[F.screen_edge(x, y, z) < .0032] = DARK        # printed black border of the bonded glass
    m[(F.screen_edge(x, y, z) < .0032) & (x > F.cowl_x(y) - .115)] = SEAL
    pane = F.backlight_edge(x, y, z)
    m[pane < .0036] = GLOSS
    m[np.abs(pane) < .0036] = SEAL
    m[back & low & (F.vent_sd(x, y, z) < 0)] = BLACK
    deep = so < -.0095
    pod = F.pod_sd(x, y, z)
    m[front & low & ((pod < -.0020) | (pod < .0005) & (F.pod_in_sd(x, y, z) < .0015))] = PANEL
    m[front & low & deep & ((F.slot_sd(x, y, z) < .003) | (F.open_low_sd(x, y, z) < .004))] = BLACK
    m[(x > .80) & (z > .72) & (so < -.0012) & (np.abs(F.bonnet_region(x, y, z)) < .0045)] = SEAL        # the dark shut line
    gap = (so < -.0014) & (so > -.012)            # shut lines read as thin dark lines, not as bright edges
    for ol in (F.FRONT_DOOR, F.REAR_DOOR):
        m[gap & (ay > .40) & (np.abs(F.rounded(x, z, *ol)) < .0055)] = SEAL
    m[gap & back & (np.abs(F.tailgate_region(x, y, z)) < .0055)] = SEAL
    m[F.wheelhouse(x, y, z) > -.007] = BLACK
    m[(z < .30) & (np.abs(x) < 1.0) & (ay < .80)] = BLACK
    hole = front & ((bar < .010) | (pod < .010) | (F.grille_sd(x, y, z) < .010) | (F.slot_sd(x, y, z) < .010) | (F.open_low_sd(x, y, z) < .010)) | back & ((tail < .010) | (F.tray_sd(x, y, z) < .010) | (F.vent_sd(x, y, z) < .010))
    rim = inner & ~hole
    for hx, hz in F.HANDLES:                      # the finger bowls behind the door handles keep the paint
        rim &= ~((ay > .6) & (so > -.026) & (np.hypot((x - hx) / .122, (z - hz + .05 * (x - hx)) / .068) < 1))
    m[rim] = TRIM
    m[rim & (x > .95) & (z < 1.10)] = PAINT       # under the bonnet
    # Both walls of every gap are dark right through the panel, so no lit edge shows in it.
    for ol in (F.FRONT_DOOR, F.REAR_DOOR):
        m[(so < -.0014) & (so > -.034) & (ay > .40) & (np.abs(F.rounded(x, z, *ol)) < .0075)] = SEAL
    m[(so < -.0012) & (so > -.034) & (x > .80) & (z > .72) & (np.abs(F.bonnet_region(x, y, z)) < .0075)] = SEAL
    m[(so < -.0014) & (so > -.034) & back & (np.abs(F.tailgate_region(x, y, z)) < .0075)] = SEAL
    return m


ONLY = set(sys.argv[3].split(',')) if len(sys.argv) > 3 else None


def want(k):
    return ONLY is None or k in ONLY


box_lo, box_hi = (-1.90, -.90, .16), (2.06, .90, 1.66)
if want('body'):
    polygonise('Body', F.body, box_lo, box_hi, skin)

if want('lids'):
    polygonise('Bonnet', F.lid('Bonnet'), (.80, -.80, F.BONNET_LOW - .01), (2.05, .80, 1.18), skin)
    polygonise('Tailgate', F.lid('Tailgate'), (-1.90, -.74, F.GATE_LOW - .03), (-1.13, .74, 1.64), skin)

# Lit parts of the tail lamps, frame 14, and the line across the tailgate, frame 17.
BARS_OUT = [[(984, 325.6), (1003, 327.6), (1032.6, 327.2), (1032.8, 329.8), (1005, 330.6)],
            [(996, 333.6), (1027.6, 333.4), (1027.6, 338.6), (1004, 338.4)]]
LINE = [(990, 331.9), (900, 330.9), (860, 330.2), (819, 328.6), (819, 331.6), (860, 333), (900, 334), (990, 335.5)]
_polys = [F.outline(p, .3) for p in BARS_OUT]
_line = F.outline(LINE, .3)


def lit(x, y, z):
    """Negative inside the red light bars."""
    u, v, k = F.shot(14, x, y, z)
    d = np.minimum(*[F.rounded(u, v, *p) for p in _polys])
    d = np.where(F.gate_side(x, y, z) > 0, d, 9)
    u, v, _ = F.shot(17, x, y, z)
    return np.minimum(d, np.where(F.gate_side(x, y, z) < 0, F.rounded(u, v, *_line), 9)) * k


def tail_region(x, y, z):
    """The whole lamp: the outer unit, and the band that runs on across the tailgate."""
    return np.minimum(F.tail_sd(x, y, z), np.maximum(np.maximum(F.band_sd(x, y, z), np.abs(y) - .62), x + 1.35))


_uc = F.unit_clear_sd
tail_mat = lambda x, y, z: np.where(lit(x, y, z) < 0, RED, np.where((_uc(x, y, z) < 0) & (F.gate_side(x, y, z) > 0), CLEAR, DARK))


def fixed_glass(x, y, z):
    g = np.maximum(F.windows(x, y, z) - .003, -1.30 - x)      # the rear window lifts with the tailgate
    for outline, sign in F.DOORS.values():
        g = np.maximum(g, F.GAP - F.door_region(x, y, z, outline, sign))
    return g


glass_mat = lambda x, y, z: np.full(x.shape, GLASS)
if want('glass'):
    patch('Glass', .0075, fixed_glass, (-1.25, -.80, .95), (1.30, .80, 1.62), glass_mat)
    patch('Tailgate glass', .0075, lambda x, y, z: F.backlight_cut(x, y, z) - .003, (-1.80, -.72, 1.00), (-1.20, .72, 1.45), glass_mat)
for name, (ol, sign) in F.DOORS.items():
    if not want(name[-2:]):
        continue
    xs = [p[0] for p in ol[0]]
    ylo, yhi = (.3, .90) if sign > 0 else (-.90, -.3)
    lo, hi = (min(xs) - .05, ylo, .30), (max(xs) + .05, yhi, 1.56)
    polygonise(name, F.door(name), lo, hi, skin)
    patch(name + ' glass', .0075, lambda x, y, z, o=ol, s=sign: np.maximum(
        F.side_windows(x, y, z) - .003, F.door_region(x, y, z, o, s) + F.GAP), lo, hi, glass_mat)

if want('lamps'):
    flat = lambda k: (lambda x, y, z: np.full(x.shape, k))
    for s, sy in (('L', 1), ('R', -1)):
        ys = (.28, .90) if sy > 0 else (-.90, -.28)
        side_ = lambda fn, sy=sy: (lambda x, y, z: np.maximum(fn(x, y, z), -sy * y))
        lo, hi = (1.30, ys[0], .86), (2.03, ys[1], 1.06)
        patch('Headlamp lens ' + s, .0008, lambda x, y, z: F.headlamp_sd(x, y, z) + .0010, lo, hi, flat(GLASS))
        patch('Headlamp DRL ' + s, .0032, F.drl_sd, lo, hi, flat(CLEAR))
        patch('Headlamp branch ' + s, .0032, F.cells_sd, lo, hi, flat(CLEAR))
        lo, hi = (1.40, ys[0], .50), (2.03, ys[1], .92)
        patch('Projector lens ' + s, .0130, lambda x, y, z: F.head_sd(x, y, z), lo, hi, flat(GLASS))
        rl, rh = (-1.90, ys[0], .84), (-1.20, ys[1], 1.20)
        off = F.gate_side
        patch('Tail lamp ' + s, .0006, lambda x, y, z: np.maximum(F.tail_sd(x, y, z) + .0025, .0040 - off(x, y, z)), rl, rh, tail_mat)
        patch('Tail lamp gate ' + s, .0006, side_(lambda x, y, z: np.maximum(tail_region(x, y, z) + .0015, off(x, y, z) + .0060)), (-1.90, -.01 if sy > 0 else -.74, .84), (-1.40, .74 if sy > 0 else .01, 1.20), tail_mat)
        rl, rh = (-1.88, ys[0], .30), (-1.45, ys[1], .84)
        patch('Reflector ' + s, .0045, F.unit_red_sd, rl, rh, flat(RED))
    patch('Rear bumper lamp', .0010, F.low_lamp_sd, (-1.90, -.20, .30), (-1.60, .20, .70), flat(CLEAR))
# Wheel: five dark spokes, each ending in a bright faceted block hatched towards the rim, traced on the side-on frame.
# Local axes: u to the right as seen from outside, v up, w outwards along the axle. One traced unit is 1/432 of the flange.
PX = .2146 / 432
BLOCK = [(-250, 327), (-300, 410), (20, 540), (25, 424), (-120, 297), (-135, 284), (-190, 287)]
HATCH = [(-206, 366), (-260, 450), (20, 560), (14, 428), (-126, 306)]
WINDOW = [(30, 402), (120, 412), (228, 340), (210, 268), (90, 142), (45, 126), (-8, 150), (-116, 288)]
RIDGE = [(-6, 0), (6, 0), (6, 285), (-6, 285)]
_sc = lambda q: np.array(q, float) * PX
FLANGE = .0890


def wheel_plan(u, v, pts, r=.002, turn=0.):
    d = None
    o = F.outline(_sc(pts), r)
    for k in range(5):
        a = 2 * np.pi * k / 5 + turn
        c, s = np.cos(a), np.sin(a)
        q = F.rounded(u * c - v * s, u * s + v * c, *o)
        d = q if d is None else np.minimum(d, q)
    return d


def wheel_face(r):
    return .0800 + .0070 * F.sstep(.04, .19, r)


def wheel_bright(u, v):
    r = np.hypot(u, v)
    return np.maximum(wheel_plan(u, v, BLOCK), r - 432 * PX)


def hatching(u, v):
    """Dark grooves across each bright block, parallel to its leading edge."""
    g = np.full(np.shape(u), 9.)
    for k in range(5):
        a = 2 * np.pi * k / 5
        c, s = np.cos(a), np.sin(a)
        p, q = (u * c - v * s) / PX, (u * s + v * c) / PX
        d = ((p + 120) * -127 + (q - 297) * 145) / 193          # across the lines
        t = np.abs((d - 14) % 21.6 - 10.8) - 6.4
        g = np.minimum(g, np.maximum(-t - 1.6, F.rounded(p, q, *F.outline(HATCH, 2.))) * PX)
    return g


def wheel(u, v, w):
    r = np.hypot(u, v)
    down = wheel_face(r) - w                                      # depth below the bright blocks' face
    b, hole = wheel_bright(u, v), wheel_plan(u, v, WINDOW, .008)
    top = .0060 * F.sstep(0, .0040, b) * F.sstep(.022, .050, r) - .0030 * F.sstep(.0075, .0035, wheel_plan(u, v, RIDGE, .001, -.49)) * F.sstep(.060, .075, r)
    f = F.smax(top - down, down - (.046 - .012 * F.sstep(.05, .20, r)), .003) * .62
    f = F.smax(f, -(hole + np.clip(down - top, 0, .035) * .34), .0025)      # openings narrow as they go in
    f = np.maximum(f, r - .2085)
    for a in range(4):
        t = np.pi / 2 * a
        bolt = np.hypot(u - .0500 * np.cos(t), v - .0500 * np.sin(t)) - .0115
        f = F.smax(f, -np.maximum(bolt, down - .022), .002)
    return f


def wheel_mat(u, v, w):
    r = np.hypot(u, v)
    m = np.full(u.shape, BLACK)
    m[(wheel_bright(u, v) < 0) & (wheel_face(r) - w < .0030) & (hatching(u, v) > 0)] = CHROME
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


# The roof rail's middle line: side-on picture rows, at the distance out that frames 2 and 14 show.
RAIL = []
_e, _rt, _up, _fw = F.pose(8)
for u, v, y in ((963, 178.5, .517), (971, 174.6, .517), (1000, 173.8, .515), (1050, 174, .510), (1100, 175.6, .502), (1150, 178, .490), (1186, 181, .478), (1195, 184.5, .474)):
    d = ((u - F.CU) * _rt - (v - F.CV) * _up) / F._F + _fw
    RAIL.append([float(q) for q in _e + d * (y - _e[1]) / d[1]])
nose = lambda q: [(1920 - a, b) for a, b in q]
_z = lambda frame, u, v: float(F.lift(frame, [(u, v)])[0, 2])
FIN_V = [366, 372, 379, 386, 393, 400, 406, 411, 415]
_o, _c = F.sunroof_outline()
anchors = {
    'fins': [[p[:3] + [F.grille_depth(v)] for p, v in zip(px(35, [(961 + 10. * k, v) for v in FIN_V if F.rounded(961 + 10. * k, v, *F.outline(F.GRILLE, .8)) < -1.5]), FIN_V)] for k in range(14)],
    'mesh': [[ahead(y, z) for y in np.linspace(-.62, .62, 125)] for z in np.linspace(.36, .80, 23)],
    'handle_front': side(*F.HANDLES[0]), 'lock': side(-.125, F.HANDLES[0][1] - .003),
    'hinge_front': side(.790, .68), 'hinge_rear': side(max(p[0] for p in F._B) - .006, .68),
    'mirror': side(.615, 1.075), 'badge': px(35, [(961, 309.5)])[0], 'plate_front': px(35, [(961, 378.5)])[0], 'plate_rear': px(17, [(959, 436.5)])[0],
    'camera': px(35, [(961, 347)])[0],
    'badge_rear': px(17, [(959, 350.5)])[0], 'name': [behind(0, _z(17, 959, 392))], 'stop': px(17, [(959, 242.5)])[0], 'gate_strip': px(17, [(925, 337.4), (936, 337.4), (948, 337.4), (959, 337.4)]),
    'door_badge': px(8, [(833, 386.5), (848.6, 386.5)]),
    'wiper': [[above(1.095, .10), above(.97, -.19)], [above(1.000, .520), above(.97, .27)]],
    'blade': [[above(x, y) for x, y in zip(np.linspace(a, b, 5), np.linspace(c, d, 5))] for a, b, c, d in ((1.050, .800, .02, -.545), (.960, 1.040, .545, .13))],
    'rear_blade': px(14, [(1080, 296.8), (1100, 295.2), (1120, 293.4), (1140, 291), (1158, 288.6)]), 'rear_pivot': px(14, [(1157, 294)])[0],
    'fog_front': px(35, [(1116.6, 351), (1125.4, 351)], .016), 'projector': px(35, [F.HEAD_AT], .014)[0], 'reflector_front': px(35, [(1109.5, 336.5)], .018)[0],
    'pod_ledges': [px(35, q, .010) for q in ([(1096.6, 343.6), (1115, 343.4), (1134.6, 343.2)], [(1105, 358.6), (1120, 358.2), (1134.4, 357.6)])],
    'pod_ribs': [px(35, between((u, 361.5), (u, v), 4), .020) for u, v in ((1112, 369), (1116, 375), (1120, 380), (1124, 384.5), (1128, 386))],
    'vents': [px(14, q, .008) for q in ([(996.4, 438), (1003, 437.6)], [(998.8, 442.6), (1004.6, 442.2)], [(1001, 447.4), (1006, 447)], [(1003.4, 452), (1007.4, 451.6)])],
    'sensors': [px(17, [(880, 435)])[0]],
    'sunroof': [[above(*(_c + (q - _c) * s)) for q in _o] for s in np.r_[1., np.linspace(1, .06, 14)[1:]]],
    'antenna': above(-1.000, 0),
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
