"""Polygonise the Hyundai Creta field into named parts for BlenderCLI.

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

PAINT, TRIM, SEAL, CHROME, BLACK, GLASS, PANEL = range(7)      # PANEL: the black plastic of the cladding
AMBER, CLEAR, RED, DARK = 7, 8, 9, 10
ROOF, SILVER, GREY = 12, 13, 14               # the roof's own paint; the satin silver of the skid plates and sill strips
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
    # A lamp traced on a picture is a cone: keep it off the wheel wells it would otherwise reach.
    full = lambda x, y, z: np.where(np.maximum(region(x, y, z), F.wheelhouse(x, y, z) + .012) < 0, classify(x, y, z), 255)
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
    front, back = x > .95, x < -1.0
    t = .0022
    lamp, tail = F.headlamp_sd(x, y, z), F.tail_sd(x, y, z)
    bezel, low, vent = F.bezel_sd(x, y, z), F.low_sd(x, y, z), F.vent_sd(x, y, z)
    grille, band, skid, horn, intake = F.grille_sd(y, z), F.band_sd(y, z), F.skid_sd(y, z), F.horn_sd(y, z), F.intake_sd(y, z)
    m[F.sd_poly(x, z, F.ROOF[0]) < 0] = ROOF
    m[(ay > .60) & (x > 1.30) & (np.abs(F.seam_front(x, z)) < t) & (lamp > 0) & (F.bonnet_region(x, y, z) > .004) & (bezel > 0)] = SEAL
    m[(ay > .60) & (x < -1.40) & (z < 1.05) & (np.abs(F.seam_rear(x, z)) < t) & (tail > 0)] = SEAL
    # Black cladding: round the arches and along the sills, the lower corners of the nose and the whole rear bumper's foot.
    side = ay > .55
    m[side & (F.sd_poly(x, z, F.CLAD) < 0) & (x < 1.80)] = PANEL
    m[front & (x > 1.45) & (z < F.CLAD_FRONT)] = PANEL
    m[back & (x < -1.70) & (z < F.rear_black(ay))] = PANEL
    m[side & (F.sd_poly(x, z, F.SILL) < 0)] = GREY
    m[front & (band < 0)] = PANEL
    m[front & (F.corner_sd(x, y, z) < 0)] = PANEL
    m[front & (skid < 0)] = SILVER
    m[back & (x < -1.6) & (F.skidr_sd(y, z) < 0)] = SILVER
    m[back & (x < -1.6) & (F.footr_sd(y, z) < .001)] = PANEL
    m[back & (x < -1.6) & (np.abs(z - F.GATE_LOW - .002) < .0030) & (ay < .62)] = SEAL
    m[front & (bezel < 0)] = DARK
    m[front & (np.abs(lamp) < .0030)] = SEAL
    m[back & (np.abs(tail) < .0014)] = SEAL
    m[F.side_cut(x, y, z, F.DLO) < .001] = DARK
    m[F.side_cut(x, y, z, F.QUARTER_BLACK) < 0] = DARK
    m[(np.abs(F.side_cut(x, y, z, F.GARNISH)) < .0016)] = SEAL
    m[F.pillar_sd(x, y, z) < 0] = DARK
    m[F.screen_edge(x, y, z) < .001] = DARK        # printed black border of the bonded glass
    m[(F.screen_edge(x, y, z) < .001) & (x > 1.070 - .38 * y * y)] = SEAL
    m[F.backlight_edge(x, y, z) < .001] = DARK
    m[back & (z > 1.42) & (z < 1.57) & (x < -1.55) & (ay < .66) & (so > -.012) & F.under_lip(x, y, z)] = BLACK        # below the spoiler
    deep = so < -.0085
    m[front & deep & ((lamp < .006) | (grille < .006) | (intake < .008) | (vent < .006) | (low < .006))] = BLACK
    m[front & (grille < .0040) & (so > -.012)] = BLACK
    m[front & (grille < -.004) & (ay > F.PLATE_Y + .004) & (so > -.020)] = GREY
    m[front & (so < -.0015) & (lamp < .0010)] = BLACK
    m[front & (vent < .0015)] = PANEL
    m[front & (z > .72) & (so < -.0012) & (np.abs(F.bonnet_region(x, y, z)) < .007)] = SEAL        # the dark shut line
    m[back & (x < -1.6) & (so < -.003) & (tail < .004)] = BLACK
    m[back & (x < -1.6) & (F.mesh_sd(y, z) < .001)] = BLACK
    m[back & (x < -1.6) & (F.pod_sd(x, y, z) < 0)] = DARK
    gap = (so < -.0014) & (so > -.012)            # shut lines read as thin dark lines, not as bright edges
    for ol in (F.FRONT_DOOR, F.REAR_DOOR):
        m[gap & (ay > .40) & (np.abs(F.rounded(x, z, *ol)) < .0055)] = SEAL
    m[gap & back & (np.abs(F.tailgate_region(x, y, z)) < .0055)] = SEAL
    m[F.wheelhouse(x, y, z) > -.007] = BLACK
    m[(z < .330) & (np.abs(x) < 1.0) & (ay < .82)] = BLACK
    rim = inner & ~(front & (horn < .012)) & ~(back & (F.hornr_sd(y, z) < .012)) & ~(front & ((lamp < .008) | (grille < .008) | (intake < .010) | (low < .010) | (vent < .010))) & ~(back & ((F.recess_sd(y, z) < .010) | (F.pod_sd(x, y, z) < .008) | (tail < .008)))
    m[rim] = TRIM
    m[rim & (x > .95) & (z < 1.10)] = PAINT       # under the bonnet
    m[(F.wheelhouse(x, y, z) > -.035) & (ay < .62)] = BLACK       # the inner walls of the wheel wells
    return m


ONLY = set(sys.argv[3].split(',')) if len(sys.argv) > 3 else None


def want(k):
    return ONLY is None or k in ONLY


box_lo, box_hi = (-2.18, -.935, .20), (2.21, .935, 1.67)
if want('body'):
    polygonise('Body', F.body, box_lo, box_hi, skin)

if want('lids'):
    polygonise('Bonnet', F.lid('Bonnet'), (.98, -.88, F.BONNET_LOW - .01), (2.14, .88, 1.20), skin)
    polygonise('Tailgate', F.lid('Tailgate'), (-2.18, -.70, F.GATE_LOW - .02), (F.GATE_FRONT - .03, .70, 1.66), skin)


def tail_mat(x, y, z):
    """Black gloss panel with the red bar that turns down into a block at each side, and thin indicators below."""
    m = np.full(x.shape, DARK)
    u, v, _ = F.shot(30, x, y, z)
    gate = np.abs(y) < F.gate_y(z)
    m[gate & (F.red_sd(y, z) < 0)] = RED
    m[gate & (F.flash_sd(y, z) < 0)] = AMBER
    m[~gate & (F.rounded(u, v, *F.outline(F.RED_OUT, .6)) < 0)] = RED
    m[~gate & (F.rounded(u, v, *F.outline(F.FLASH_OUT, .6)) < 0)] = AMBER
    m[F.tail_sd(x, y, z) > -.0030] = DARK
    return m


def fixed_glass(x, y, z):
    g = np.maximum(F.windows(x, y, z) - .003, -1.50 - x)      # the rear window lifts with the tailgate
    for outline, sign in F.DOORS.values():
        g = np.maximum(g, F.GAP - F.door_region(x, y, z, outline, sign))
    return g


glass_mat = lambda x, y, z: np.full(x.shape, GLASS)
if want('glass'):
    patch('Glass', .0075, fixed_glass, (-1.40, -.84, .98), (1.25, .84, 1.60), glass_mat)
    patch('Tailgate glass', .0075, lambda x, y, z: F.backlight_cut(x, y, z) - .003, (-2.10, -.70, 1.14), (-1.45, .70, 1.56), glass_mat)
    for s, sy in (('L', 1), ('R', -1)):
        patch('Pillar garnish ' + s, -.0030, lambda x, y, z, sy=sy: np.maximum(np.maximum(F.side_cut(x, y, z, F.GARNISH), -sy * y),
              F.GAP - np.minimum(*[F.rounded(x, z, *o) for o in (F.FRONT_DOOR, F.REAR_DOOR)])), (-1.75, min(sy * .4, sy * .92), 1.20), (.25, max(sy * .4, sy * .92), 1.60), lambda x, y, z: np.full(x.shape, CHROME))
for name, (ol, sign) in F.DOORS.items():
    if not want(name[-2:]):
        continue
    xs = [p[0] for p in ol[0]]
    ylo, yhi = (.3, .935) if sign > 0 else (-.935, -.3)
    lo, hi = (min(xs) - .05, ylo, .30), (max(xs) + .05, yhi, 1.60)
    polygonise(name, F.door(name), lo, hi, skin)
    patch(name + ' glass', .0075, lambda x, y, z, o=ol, s=sign: np.maximum(
        F.side_windows(x, y, z) - .003, F.door_region(x, y, z, o, s) + F.GAP), lo, hi, glass_mat)


def seen(frame, pts, grow=0.):
    """A lamp's lit part, traced on a frame, as a region of the skin."""
    q = F.outline(pts, .6)
    return lambda x, y, z: np.maximum(F.rounded(*F.shot(frame, x, y, z)[:2], *q) * .0045 + grow, 1.2 - np.abs(x))


if want('lamps'):
    full = lambda k: lambda x, y, z: np.full(x.shape, k)
    for s, sy in (('L', 1), ('R', -1)):
        ys = (.30, .90) if sy > 0 else (-.90, -.30)
        lo, hi = (1.55, ys[0], .84), (2.18, ys[1], 1.02)
        patch('Headlamp lens ' + s, .0005, lambda x, y, z: F.headlamp_sd(x, y, z) + .0025, (1.55, min(ys[0], sy * .01), .84), (2.18, max(ys[1], sy * .01), 1.02), full(GLASS))
        patch('Headlamp back ' + s, .0300, lambda x, y, z: F.headlamp_sd(x, y, z) + .0030, (1.50, min(ys[0], sy * .01), .84), (2.18, max(ys[1], sy * .01), 1.02), full(DARK))
        patch('Headlamp DRL ' + s, .0090, lambda x, y, z: np.minimum(seen(6, F.DRL_IN)(x, y, z), seen(6, F.DRL_OUT)(x, y, z)), lo, hi, full(CLEAR))
        patch('Headlamp indicator ' + s, .0150, seen(6, F.FLASHER), lo, hi, full(CLEAR))
        lo, hi = (1.40, ys[0], .48), (2.18, ys[1], .84)
        patch('Low lamp lens ' + s, .0015, lambda x, y, z: F.low_sd(x, y, z) + .0020, lo, hi, full(GLASS))
        patch('Low lamp back ' + s, .0420, lambda x, y, z: F.low_sd(x, y, z) + .0030, lo, hi, full(DARK))
        rl, rh = (-2.18, min(sy * .58, sy * .92), .92), (-1.55, max(sy * .58, sy * .92), 1.20)
        off = lambda x, y, z: np.abs(y) - F.gate_y(z)
        patch('Tail lamp ' + s, -.002, lambda x, y, z: np.maximum(F.tail_sd(x, y, z) + .0025, .0035 - off(x, y, z)), rl, rh, tail_mat)
        patch('Tail lamp gate ' + s, -.002, lambda x, y, z: np.maximum(np.maximum(F.tail_sd(x, y, z) + .0025, off(x, y, z) + .0035), .0002 - sy * y), (-2.18, min(0, sy * .66), .92), (-1.55, max(0, sy * .66), 1.20), tail_mat)
        patch('Reflector ' + s, .008, lambda x, y, z: F.reflector_sd(x, y, z) + .001, (-2.18, ys[0], .54), (-1.60, ys[1], .82), full(RED))
    patch('Nose light bar', .0070, lambda x, y, z: np.maximum(F.strip_sd(y, z) + .0045, 1.6 - x), (1.90, -.36, .88), (2.18, .36, .98), full(CLEAR))

# Wheel: five twisted blades with bright tips, traced on the side-on frame about its hub. Local axes: u to the
# right as seen from outside, v up, w outwards along the axle.
PX = .000777
_flip = lambda q: (np.array(q, float) - (370., 380.)) * (PX, -PX)
TIP_L = _flip([(222, 136), (255, 111), (292, 94), (377, 121), (380, 178), (300, 157)])
TIP_R = _flip([(383, 121), (404, 87), (430, 87), (466, 104), (447, 110), (388, 174)])
WINDOW = _flip([(454, 118), (470, 110), (512, 134), (552, 167), (557, 306), (546, 318), (474, 335), (458, 305), (456, 262), (453, 228)])
BLADE = _flip([(386, 178), (447, 111), (452, 118), (451, 228), (446, 262), (440, 335), (405, 345), (376, 335), (372, 270)])
NOTCH = _flip([(296, 90), (400, 80), (379, 119)])


def wheel_plan(u, v, pts, r=.002):
    d = None
    q = F.outline(pts, r)
    for k in range(5):
        c, s = np.cos(2 * np.pi * k / 5), np.sin(2 * np.pi * k / 5)
        e = F.rounded(u * c - v * s, u * s + v * c, *q)
        d = e if d is None else np.minimum(d, e)
    return d


def wheel_top(u, v):
    """Depth of the dark surfaces below the bright face: each blade tilts away to one side, the notches sit low."""
    r, a = np.hypot(u, v), np.arctan2(u, v) - .04            # clockwise from the crease of the upright spoke
    a = (a + .32) % (2 * np.pi / 5) - .32
    side = r * np.sin(a)
    tilt = np.clip(side + .004, 0, .07) * .30
    bright = np.minimum(wheel_plan(u, v, TIP_L), wheel_plan(u, v, TIP_R))
    dark = .0015 + tilt * F.sstep(.03, .08, r)
    dark = np.where(wheel_plan(u, v, NOTCH, .001) < 0, .012, dark)
    return np.where(bright < 0, 0., np.minimum(dark, np.clip(bright, 0, 1) * 1.2 + .0010)), bright, r


def wheel(u, v, w):
    top, bright, r = wheel_top(u, v)
    face = .0560 + .0110 * F.sstep(.04, .19, r) - .004 * F.sstep(.212, .227, r)
    down = face - top - w
    f = F.smax(-down, down - (.034 - .012 * F.sstep(.05, .20, r)), .003) * .8
    f = F.smax(f, -(wheel_plan(u, v, WINDOW, .003) + np.clip(down, 0, .03) * .30), .0025)
    f = np.maximum(f, r - .2270)
    for a in range(5):
        c, s = np.cos(2 * np.pi * a / 5 + .74), np.sin(2 * np.pi * a / 5 + .74)
        f = F.smax(f, -np.maximum(np.hypot(u - .0530 * c, v - .0530 * s) - .0135, down - .016), .002)
    return f


def wheel_mat(u, v, w):
    top, bright, r = wheel_top(u, v)
    face = .0560 + .0110 * F.sstep(.04, .19, r) - .004 * F.sstep(.212, .227, r)
    m = np.full(u.shape, BLACK)
    m[((bright < -.0002) | (r > .2235)) & (face - w < .0022) & (wheel_plan(u, v, NOTCH, .001) > .0005) & (wheel_plan(u, v, WINDOW, .003) > .0008)] = CHROME
    return m


if want('wheel'):
    keep, H = H, .0021
    polygonise('Wheel', wheel, (-.2300, -.2300, .018), (.2300, .2300, .072), wheel_mat)
    H = keep
if not want('anchors'):
    sys.exit()

O = F.outer


def normal(p, fn=O, e=.003):
    x, y, z = p
    g = np.array([fn(x + e, y, z) - fn(x - e, y, z), fn(x, y + e, z) - fn(x, y - e, z), fn(x, y, z + e) - fn(x, y, z - e)], float).ravel()
    return (g / np.linalg.norm(g)).round(4).tolist()


def on(start, d, length=1.4):
    p = F.surface(O, start, d, length=length, steps=280)
    return [float(v) for v in p] + normal(p)


side = lambda x, z: on((x, 1.0, z), (0, -1, 0))
ahead = lambda y, z: on((2.3, y, z), (-1, 0, 0))
behind = lambda y, z: on((-2.3, y, z), (1, 0, 0))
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
    sq = lambda v: np.sign(v) * np.abs(v) ** .42
    q = np.stack([c[0] + h[0] * sq(np.cos(t)), c[1] + h[1] * sq(np.sin(t))], 1)
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(np.r_[q, q[:1]], axis=0), axis=1))]
    u = np.linspace(0, d[-1], 96, endpoint=False)
    return [side(float(np.interp(a, d, np.r_[q[:, 0], q[0, 0]])), float(np.interp(a, d, np.r_[q[:, 1], q[0, 1]]))) for a in u]


# Roof rails: from frame 35 for length and height, from the roof's own edge for the width.
RAIL = F.side_px([(545, 43), (560, 41), (600, 40), (700, 40.5), (780, 43), (838, 49)])
rail_y = lambda x: .522 + .025 * F.sstep(-1.45, -.2, x) - .010 * F.sstep(-.1, .1, x)

anchors = {
    'flap': flap(),
    'rail': [above(x, float(rail_y(x))) for x in np.linspace(-1.42, .02, 25)],
    'handle_front': side(*F.HANDLES[0]), 'handle_rear': side(*F.HANDLES[1]),
    'hinge_front': side(.838, .72), 'hinge_rear': side(-.215, .72),
    'mirror': side(.700, 1.098), 'badge': ahead(0, .825), 'plate_front': ahead(0, .585), 'plate_rear': behind(0, .925),
    'camera': ahead(0, .763), 'camera_rear': behind(0, 1.005), 'badge_rear': px(26, [(584, 156.5)])[0],
    'name': px(26, between((447.5, 202.8), (485.5, 202.8), 13)), 'trim': px(26, between((699, 202.8), (714, 202.8), 5)),
    'stop': px(26, [(584, 53)])[0], 'low': px(6, [(473, 232), (473, 252)], .030),
    'vent': [px(6, [(455 + d, 281.5 + d * .85), (478, 281.5 + d * .85), (497 + d * .6, 281.5 + d * .85)]) for d in (0, 8)],
    'cells': [px(6, [a, b], .006) for a, b in (((450, 188.3), (446, 198)), ((462, 187.3), (458, 197.8)))],
    'wiper': [[above(1.128, .10), above(1.0, -.17)], [above(1.052, .545), above(1.0, .29)]],
    'blade': [[above(x, y) for x, y in zip(np.linspace(a, b, 5), np.linspace(c, d, 5))] for a, b, c, d in ((1.100, 1.000, .03, -.545), (1.005, 1.085, .530, .10))],
    'rear_wiper': [behind(0, 1.225)], 'rear_blade': [behind(y, z) for y, z in zip(np.linspace(-.03, -.38, 5), np.linspace(1.245, 1.240, 5))],
    'grille': [[ahead(y, z) for y in np.linspace(-.70, .70, 141)] for z in np.linspace(.34, .98, 33)],
    'tail_skid': [[behind(y, z) for y in np.linspace(-.46, .46, 47)] for z in (.655, .634, .613)],
    'intake_rim': [ahead(*p) for p in F.outline_points(F.INTAKE_YZ, r=.008)],
    'sensors': [px(26, [(455, 235)])[0], px(26, [(530, 235)])[0], ahead(.30, .587), ahead(.56, .585)],
    'antenna': above(float(F.side_px([(818, 40)])[0][0]), 0),
}
(out / 'anchors.json').write_text(json.dumps(anchors, indent=1))

# Contact shadow: occupancy below the sills, blurred more the higher it sits.
G = .01
gx, gy = np.arange(-3.4, 3.4, G), np.arange(-1.8, 1.8, G)
shade = np.zeros((len(gy), len(gx)))
yy = gy[:, None]
for z in np.arange(.30, .98, .04):
    occ = (F.solid(gx[None, :], gy[:, None], z) < 0).astype(float)
    shade += gaussian_filter(occ, ((z - .08) * .55 + .03) / G) * np.exp(-(z - .30) / .28) * .22
for sx in (1, -1):
    for sy in (1, -1):
        tyre = ((np.abs(gx[None, :] - F.AXLES[0 if sx > 0 else 1]) < .15) & (np.abs(gy[:, None] - sy * F.TRACK_Y[0 if sx > 0 else 1]) < .104)).astype(float)
        shade += gaussian_filter(tyre, .05 / G) * .9 + gaussian_filter(tyre, .016 / G) * .6
shade = np.clip(shade, 0, 1)
img = (255 * (1 - shade) ** 1.0).astype(np.uint8)
iio.imwrite(out / 'ground.png', img)
print('ground.png', img.shape)
