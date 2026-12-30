"""Polygonise the Hyundai Elantra field into named parts for BlenderCLI.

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
WINE, SMOKE = 12, 13                # tail lamp: dark red, and the smoked outer end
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
    grille, fog, lip = F.grille_sd(y, z), F.fog_sd(x, y, z), F.lip_sd(y, z)
    black, wedge = F.black_sd(y, z), F.wedge_sd(x, y, z)
    m[(ay > .60) & (x > 1.30) & (np.abs(F.seam_front(x, z)) < t) & (lamp > 0) & (F.bonnet_region(x, y, z) > .004)] = SEAL
    m[(ay > .60) & (x < -1.40) & (z < .95) & (np.abs(F.seam_rear(x, z)) < t) & (tail > 0)] = SEAL
    m[front & (x > 1.72) & (z < F.low_z(ay))] = PANEL
    m[front & (lip < 0)] = DARK
    m[front & (fog < 0)] = DARK
    m[front & (np.abs(lamp) < .0030)] = SEAL
    m[back & (x < -1.9) & ((black < 0) | (wedge < 0))] = DARK
    m[back & (x < -1.9) & (F.recess_sd(y, z) < -.012) & (so < -.020)] = PANEL
    m[back & (tail > -.0014) & (tail < .0030)] = SEAL
    m[F.side_cut(x, y, z, F.DLO) < .0032] = DARK
    m[F.screen_edge(x, y, z) < .0032] = DARK        # printed black border of the bonded glass
    m[(F.screen_edge(x, y, z) < .0032) & (x > F.cowl_x(y) - .070)] = SEAL
    m[F.backlight_edge(x, y, z) < .0032] = DARK
    top = z > 1.25
    if top.any():
        r = F.sunroof(x, y, z)
        m[r < 0] = SMOKE
        m[np.abs(r) < .0022] = SEAL
        m[F.ditch(x, y, z) < .0030] = SEAL
    deep = so < -.0085
    m[front & deep & ((lamp < .006) | (grille < .006) | (fog < .006))] = BLACK
    m[front & (grille < .0030) & (so > -.012)] = BLACK
    m[front & (so < -.0015) & (lamp < .0010)] = BLACK
    m[front & (z > .62) & (so < -.0012) & (np.abs(F.bonnet_region(x, y, z)) < .007)] = SEAL        # the dark shut line
    m[back & (x < -1.5) & (so < -.003) & (tail < .004)] = BLACK
    gap = (so < -.0014) & (so > -.012)            # shut lines read as thin dark lines, not as bright edges
    for ol in (F.FRONT_DOOR, F.REAR_DOOR):
        m[gap & (ay > .40) & (np.abs(F.rounded(x, z, *ol)) < .0055)] = SEAL
    m[gap & back & (x < -1.6) & (np.abs(F.boot_region(x, y, z)) < .0055)] = SEAL
    m[F.wheelhouse(x, y, z) > -.007] = BLACK
    for ax, ar, az in F.ARCHES:       # black mud flaps behind the wheels
        r = np.hypot(x - ax, z - az) - ar
        m[(ay > .60) & (r < .036) & (x < ax) & (x > ax - .5) & (z < .355)] = PANEL
    m[(z < .228) & (np.abs(x) < 1.0) & (ay < .82)] = BLACK
    rim = inner & ~(front & ((lamp < .008) | (grille < .008) | (fog < .008) | (lip < .008))) & ~(back & ((F.recess_sd(y, z) < .010) | (wedge < .008) | (tail < .008)))
    for hx, hz in F.HANDLES:                      # the bowls behind the handles stay paint
        rim &= ~((ay > .6) & (so > -.0178) & (np.hypot((x - hx) / .098, (z - hz + .07 * (x - hx)) / .048) < 1))
    m[rim] = TRIM
    m[rim & (x > .95) & (z < 1.02)] = PAINT       # under the bonnet
    m[(F.wheelhouse(x, y, z) > -.035) & (ay < .62)] = BLACK       # the inner walls of the wheel wells
    # Gap walls dark right through the panel, so no bright edge shows inside a shut line.
    for ol in (F.FRONT_DOOR, F.REAR_DOOR):
        m[(so < -.0014) & (so > -.034) & (ay > .40) & (np.abs(F.rounded(x, z, *ol)) < .0075)] = SEAL
    m[(so < -.0012) & (so > -.034) & (x > .95) & (z > .62) & (np.abs(F.bonnet_region(x, y, z)) < .0075)] = SEAL
    m[(so < -.0014) & (so > -.034) & back & (x < -1.6) & (np.abs(F.boot_region(x, y, z)) < .0075)] = SEAL
    return m


ONLY = set(sys.argv[3].split(',')) if len(sys.argv) > 3 else None


def want(k):
    return ONLY is None or k in ONLY


box_lo, box_hi = (-2.37, -.945, .15), (2.32, .945, 1.48)
if want('body'):
    polygonise('Body', F.body, box_lo, box_hi, skin)

if want('lids'):
    polygonise('Bonnet', F.lid('Bonnet'), (1.02, -.84, F.BONNET_LOW - .01), (2.22, .84, 1.06), skin)
    polygonise('Boot', F.lid('Boot'), (-2.37, -.68, F.GATE_LOW - .02), (-1.78, .68, 1.16), skin)


def tail_mat(x, y, z):
    """Dark red lens with red bars and chevrons, a smoked outer end and the clear part below."""
    m = np.full(x.shape, WINE)
    u, v, _ = F.shot(30, x, y, z)
    inside = lambda p, r=.6: F.rounded(u, v, *F.outline(p, r)) < 0
    # Red bars follow the lamp's long edges; two leaning ones make the chevron.
    w = v - 191.5 - (u - 626) * .060
    bars = (np.abs((w % 4.3) - 2.0) < 1.25)
    m[inside(F.TAIL_RED) & bars] = RED
    for a in (631, 643):
        s = u - a - (v - 192) * .42
        m[inside(F.TAIL_RED) & (s > 0) & (s < 6.5)] = RED
    m[inside(F.TAIL_PALE)] = SMOKE
    w = v - 191.6 - (u - 600) * -.02
    m[inside(F.TAIL_PALE) & (u > 593) & (np.abs((w % 4.4) - 1.0) < .8)] = RED
    m[inside(F.TAIL_TIP)] = SMOKE
    m[inside(F.TAIL_CLEAR)] = CLEAR
    m[F.tail_sd(x, y, z) > -.0030] = DARK
    return m


def fixed_glass(x, y, z):
    g = F.windows(x, y, z) - .003
    for outline, sign in F.DOORS.values():
        g = np.maximum(g, F.GAP - F.door_region(x, y, z, outline, sign))
    return g


glass_mat = lambda x, y, z: np.full(x.shape, GLASS)
if want('glass'):
    patch('Glass', .0075, fixed_glass, (-2.02, -.84, .88), (1.45, .84, 1.42), glass_mat)
for name, (ol, sign) in F.DOORS.items():
    if not want(name[-2:]):
        continue
    xs = [p[0] for p in ol[0]]
    ylo, yhi = (.3, .945) if sign > 0 else (-.945, -.3)
    lo, hi = (min(xs) - .05, ylo, .24), (max(xs) + .05, yhi, 1.42)
    polygonise(name, F.door(name), lo, hi, skin)
    patch(name + ' glass', .0075, lambda x, y, z, o=ol, s=sign: np.maximum(
        F.side_windows(x, y, z) - .003, F.door_region(x, y, z, o, s) + F.GAP), lo, hi, glass_mat)


def seen(frame, pts, grow=0.):
    """A lamp's lit part, traced on a frame, as a region of the skin."""
    q = F.outline(pts, .6)
    return lambda x, y, z: np.maximum(F.rounded(*F.shot(frame, x, y, z)[:2], *q) * .0045 + grow, 1.2 - np.abs(x))


def fog_mat(x, y, z):
    """The clear lamp above, dark slats below it."""
    v = F.shot(6, x, y, z)[1]
    return np.where((v > 299) & ((v - 299) % 3.2 > 1.3), DARK, CLEAR)


if want('lamps'):
    full = lambda k: lambda x, y, z: np.full(x.shape, k)
    for s, sy in (('L', 1), ('R', -1)):
        ys = (.26, .92) if sy > 0 else (-.92, -.26)
        lo, hi = (1.45, ys[0], .54), (2.32, ys[1], .92)
        patch('Headlamp lens ' + s, .0005, lambda x, y, z: F.headlamp_sd(x, y, z) + .0025, lo, hi, full(GLASS))
        patch('Headlamp back ' + s, .0360, lambda x, y, z: F.headlamp_sd(x, y, z) + .0030, lo, hi, full(DARK))
        patch('Headlamp DRL ' + s, .0100, lambda x, y, z: np.maximum(F.headlamp_sd(x, y, z) + .004, np.minimum(seen(6, F.DRL_BAR)(x, y, z), np.minimum(seen(6, F.DRL_IN)(x, y, z), seen(6, F.DRL_OUT)(x, y, z)))), lo, hi, full(CLEAR))
        patch('Fog lamp ' + s, .0120, F.fog_lens_sd, (1.55, ys[0], .24), (2.32, ys[1], .60), fog_mat)
        rl, rh = (-2.37, min(sy * .26, sy * .93), .78), (-1.55, max(sy * .26, sy * .93), 1.08)
        lid = lambda x, y, z: F.gate_sd(y, z)
        patch('Tail lamp ' + s, -.002, lambda x, y, z: np.maximum(F.tail_sd(x, y, z) + .0025, .0035 - lid(x, y, z)), rl, rh, tail_mat)
        patch('Tail lamp boot ' + s, -.002, lambda x, y, z: np.maximum(F.tail_sd(x, y, z) + .0025, lid(x, y, z) + .0035), rl, rh, tail_mat)
        rl, rh = (-2.37, min(sy * .40, sy * .93), .34), (-1.80, max(sy * .40, sy * .93), .56)
        patch('Rear fog lamp ' + s, .0060, F.fogr_sd, rl, rh, full(RED))
        patch('Reversing lamp ' + s, .0050, F.reverse_sd, rl, rh, full(CLEAR))

# Wheel: five pairs of slim machined spokes, one pair round each bolt, over dark ribs; traced on the side-on frame about
# its hub. Local axes: u to the right as seen from outside, v up, w outwards along the axle.
PX = .000650
_flip = lambda q: (np.array(q, float) - (443., 453.)) * (PX, -PX)
SPOKES = [_flip([(150, 272), (166, 243), (238, 284), (300, 318), (420, 374), (412, 394), (290, 336), (228, 308)]),
          _flip([(354, 122), (390, 116), (424, 226), (437, 272), (470, 338), (452, 348), (420, 280), (404, 234)])]
RIBS = [_flip([(400, 205), (425, 222), (536, 245), (668, 190), (676, 212), (540, 268), (418, 248)]),
        _flip([(268, 160), (284, 158), (312, 300), (296, 306)])]


def wheel_plan(u, v, shapes, r=.0015):
    d = None
    for pts in shapes:
        q = F.outline(pts, r)
        for k in range(5):
            c, s = np.cos(2 * np.pi * k / 5), np.sin(2 * np.pi * k / 5)
            e = F.rounded(u * c - v * s, u * s + v * c, *q)
            d = e if d is None else np.minimum(d, e)
    return d


def wheel_face(r):
    return .0520 + .0140 * F.sstep(.04, .19, r) - .004 * F.sstep(.212, .227, r)


def bolts(u, v):
    a = [2 * np.pi * k / 5 for k in range(5)]
    return np.min([np.hypot(u - .0555 * np.sin(b), v - .0555 * np.cos(b)) for b in a], 0)


def wheel(u, v, w):
    r = np.hypot(u, v)
    face, spoke, rib, b = wheel_face(r), wheel_plan(u, v, SPOKES), wheel_plan(u, v, RIBS), bolts(u, v)
    boss = b - .0205
    bright = F.smin(spoke, boss, .004)
    bright = np.minimum(bright, np.maximum(.2215 - r, r - .2272))
    down = face - w
    f1 = F.smax(bright - np.clip(down, 0, .04) * .10, np.maximum(-down, down - .036), .0025)
    f2 = np.maximum(np.minimum(np.minimum(rib, r - .062), np.maximum(.2060 - r, r - .2265)) - np.clip(down - .012, 0, .03) * .15, np.maximum(.012 - down, down - .040))
    f = np.minimum(f1, f2)
    f = np.maximum(f, r - .2272)
    return F.smax(f, -np.maximum(b - .0140, down - .018), .002)


def wheel_mat(u, v, w):
    r = np.hypot(u, v)
    m = np.full(u.shape, BLACK)
    m[(wheel_face(r) - w < .0024) & (bolts(u, v) > .0150)] = CHROME
    return m


if want('wheel'):
    keep, H = H, .0021
    polygonise('Wheel', wheel, (-.2300, -.2300, .010), (.2300, .2300, .072), wheel_mat)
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
ahead = lambda y, z: on((2.6, y, z), (-1, 0, 0))
behind = lambda y, z: on((-2.6, y, z), (1, 0, 0))
above = lambda x, y: on((x, y, 2.0), (0, 0, -1))


def px(frame, pts, depth=0.):
    """Points traced on a turntable frame, with skin normals, on the left side."""
    return [p.tolist() + normal(p) for p in F.lift(frame, pts, depth, O)]


def between(a, b, n):
    return [(a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t) for t in np.linspace(0, 1, n)]


def flap():
    cx, cy, r = F.FUEL
    return px(0, [(cx + r * np.cos(t), cy + r * np.sin(t)) for t in np.linspace(0, 2 * np.pi, 72, endpoint=False)])


def belt():
    """The bright strip under the side glass: its two edges on the skin, one stretch for each door."""
    parts = {}
    line = np.array(F.BELT_PX)
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
    t = np.linspace(0, d[-1], 700)
    line = np.stack([np.interp(t, d, line[:, k]) for k in (0, 1)], 1)
    run = np.gradient(line, axis=0)
    out = np.stack([-run[:, 1], run[:, 0]], 1) / np.linalg.norm(run, axis=1)[:, None]
    low, up = F.lift(0, line + out * 1.7, 0., O), F.lift(0, line + out * .6, 0., O)
    for name, ol in (('front', F.FRONT_DOOR), ('rear', F.REAR_DOOR), ('body', None)):
        cut = []
        for e in (low, up):
            q = [F.rounded(e[:, 0], e[:, 2], *o) for o in (F.FRONT_DOOR, F.REAR_DOOR)]
            keep = (F.rounded(e[:, 0], e[:, 2], *ol) < -.0035) if ol else (np.minimum(*q) > .0035) & (e[:, 0] > .5)
            i = np.flatnonzero(keep)
            cut.append(e[np.linspace(i[0], i[-1], 90 if ol else 12).round().astype(int)])
        parts[name] = [[p.tolist() + normal(p) for p in e] for e in cut]
    return parts


M27 = lambda pts: [(2 * F.CX - u, v) for u, v in pts]
anchors = {
    'flap': flap(), 'belt': belt(),
    'handle_front': side(*F.HANDLES[0]), 'handle_rear': side(*F.HANDLES[1]),
    'hinge_front': side(.875, .60), 'hinge_rear': side(-.222, .60),
    'mirror': side(.760, .985), 'badge': ahead(0, .652), 'plate_front': ahead(0, .480), 'plate_rear': behind(0, .505),
    'camera_rear': px(27, [(F.CX, 180)])[0], 'badge_rear': px(27, [(F.CX, 203)])[0],
    'name': [behind(y, .822) for y in np.linspace(.262, -.262, 13)], 'trim': px(27, M27(between((645, 238.6), (661, 238.3), 5))),
    'units': px(6, F.UNITS, .022), 'foglamp': px(6, [(493.5, 294)], .0125), 'lampedge': px(6, F.arc([(398, 254.4), (430, 254.4), (470, 253.0), (500, 250.8)], 6), .006),
    'wiper': [[above(1.380, -.07), above(1.25, -.27)], [above(1.185, .550), above(1.1, .29)]],
    'blade': [[above(x, y) for x, y in zip(np.linspace(a, b, 5), np.linspace(c, d, 5))] for a, b, c, d in ((1.368, 1.160, -.100, -.470), (1.180, 1.300, .520, .08))],
    'grille': [[ahead(y, z) for y in np.linspace(-.70, .70, 141)] for z in np.linspace(.27, .74, 48)],
    'chrome': px(9, [(588, 256.6), (612, 256.2), (636, 255.9), (660, 255.2), (680, 253.6), (700, 251.2), (712, 249.6)]),
    'bars': [px(9, r) for r in ([(568, 267.4), (600, 267.4), (630, 267), (650, 266), (667, 265.3)], [(568, 277.4), (600, 277.4), (630, 277.4), (650, 276.6), (665, 275.8)], [(568, 287.6), (600, 287.6), (630, 287.4), (650, 286.7)], [(568, 298.8), (600, 298.8), (620, 298.6), (638, 298.2)], [(568, 309.2), (600, 309.2), (620, 308.8), (631.5, 308.2)])],
    'stop': px(27, [(F.CX, 156)])[0],
    'fins': [[behind(y, z) for z in (.372, .350, .325)] for y in (.115, .335)],
    'diffuser': [behind(y, .335) for y in np.linspace(-.52, .52, 41)],
    'sensors': [px(27, M27([(637, 267)]))[0], px(27, M27([(701.5, 272.7)]))[0], px(9, [(691, 278)])[0]],
    'antenna': above(float(F.side_px([(719, 110)])[0][0]), 0),
}
(out / 'anchors.json').write_text(json.dumps(anchors, indent=1))

# Contact shadow: occupancy below the sills, blurred more the higher it sits.
G = .01
gx, gy = np.arange(-3.4, 3.4, G), np.arange(-1.8, 1.8, G)
shade = np.zeros((len(gy), len(gx)))
yy = gy[:, None]
for z in np.arange(.22, .90, .04):
    occ = (F.solid(gx[None, :], gy[:, None], z) < 0).astype(float)
    shade += gaussian_filter(occ, (z * .55 + .03) / G) * np.exp(-(z - .22) / .28) * .22
for sx in (1, -1):
    for sy in (1, -1):
        tyre = ((np.abs(gx[None, :] - F.AXLES[0 if sx > 0 else 1]) < .15) & (np.abs(gy[:, None] - sy * F.TRACK_Y[0 if sx > 0 else 1]) < .108)).astype(float)
        shade += gaussian_filter(tyre, .05 / G) * .9 + gaussian_filter(tyre, .016 / G) * .6
shade = np.clip(shade, 0, 1)
img = (255 * (1 - shade) ** 1.0).astype(np.uint8)
iio.imwrite(out / 'ground.png', img)
print('ground.png', img.shape)
