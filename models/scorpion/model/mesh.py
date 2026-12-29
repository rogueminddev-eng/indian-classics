"""Polygonise the Mahindra Scorpio-N field into named parts for BlenderCLI.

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

PAINT, TRIM, SEAL, CHROME, BLACK, GLASS, PANEL = range(7)      # PANEL: grained black of the hard top, flares and bumpers
DARK = 10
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


def patch(name, offset, region, lo, hi, classify, on=None):
    """A lens lying on the uncut skin: the iso-surface `offset` below it, cut cleanly to a region."""
    t = time.time()
    fn = lambda x, y, z: (on or F.outer)(x, y, z) + offset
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
    front, back = x > 1.60, x < -1.60
    side = ay > .55
    t = .0020
    lamp, tail = F.headlamp_sd(x, y, z), F.tail_sd(x, y, z)
    grille, bright, fog, bay, mesh_, apron, slot, skid = (g(y, z) for g in (F.grille_sd, F.bright_sd, F.fog_sd, F.bay_sd, F.mesh_sd, F.apron_sd, F.slot_sd, F.skid_sd))
    # Bare black plastic: sill cladding, bumper feet, wheel-arch lips.
    clad = F.sd_poly(x, z, F.CLAD)
    m[side & (clad < .0085)] = PANEL                          # past the step, so no bright paint edge shows
    m[front & (z < F.PAINT_LOW)] = PANEL
    m[front & (apron < 0) & (ay < .60)] = PANEL
    m[front & (skid < 0) & (ay < .66) & (z > .306)] = CHROME
    m[F.black_rear(x, y, z) < 0] = PANEL
    m[back & (F.tailskid_sd(y, z) < 0)] = CHROME
    m[(F.on_flare(x, z) < .005) & (ay > .60) & (F.flare_sd(x, y, z) < so + .0045)] = PANEL
    m[side & (F.blade_sd(x, z) < 0)] = CHROME
    # Dark lines and gaps.
    m[side & front & (z > .45) & (z < 1.0) & (np.abs(F.seam_front(x, z)) < t) & (lamp > 0) & (x < 1.86) & (m == PAINT)] = SEAL
    m[side & back & (F.seam_rear(x, z) < t) & (tail > 0) & (m == PAINT)] = SEAL
    if np.min(x) < -1.4:
        m[(y > .6) & (np.abs(F.rounded(x, z, *F.FUEL)) < .0016)] = SEAL
    m[front & (np.abs(z - F.PAINT_LOW) < .0016) & (ay > .56)] = SEAL
    m[front & (np.abs(lamp) < .0045)] = SEAL
    m[front & (bright < .0010)] = BLACK
    m[back & (np.abs(tail) < .0034)] = SEAL
    m[side & (F.sd_poly(x, z, F.DLO) < .0036)] = DARK
    m[side & (np.abs(F.sd_poly(x, z, F.DLO)) < .0038)] = SEAL            # the fold itself is matte, or it mirrors the sky
    m[(x > .2) & (F.screen_edge(x, y, z) < .0050)] = DARK          # printed black border of the bonded glass
    m[(x > .2) & (F.screen_edge(x, y, z) < .0050) & (z < 1.306)] = SEAL
    m[(x > .2) & (np.abs(F.screen_edge(x, y, z)) < .0052)] = SEAL            # matte folds here as well
    m[F.sky_sd(x, y, z) < .0010] = DARK
    m[(z > 1.7) & (np.abs(F.sky_sd(x, y, z)) < .0022)] = SEAL
    m[back & (F.backlight_edge(x, y, z) < .0040)] = DARK
    m[back & (np.abs(F.backlight_edge(x, y, z)) < .0042)] = SEAL
    m[back & (F.plate_sd(y, z) < .001) & (so < -.012)] = PANEL
    m[back & (x < -1.96) & (z < F.GLASS_LOW - .0005) & (z > F.GLASS_LOW - .028) & (ay < .66) & (tail > 0)] = DARK       # dark strip under the rear glass
    deep = so < -.0085
    m[front & deep & ((lamp < .006) | (grille < .006) | (mesh_ < .008) | (slot < .006))] = BLACK
    m[front & (so < -.0015) & (lamp < .0010)] = BLACK
    m[front & (grille < .0045) & (so > -.012)] = BLACK
    m[front & (so < -.007) & (fog < .008)] = BLACK
    m[back & (so < -.003) & (tail < .004)] = BLACK
    m[back & (so < -.006) & (F.foot_sd(y, z) < .006)] = BLACK
    gap = (so < -.0014) & (so > -.012)            # shut lines read as thin dark lines, not as bright edges
    for ol in (F.FRONT_DOOR, F.REAR_DOOR):
        m[gap & side & (np.abs(F.rounded(x, z, *ol)) < .0055)] = SEAL
    m[gap & back & (np.abs(F.tailgate_region(x, y, z)) < .0055)] = SEAL
    m[gap & (x > .60) & (z > 1.06) & (np.abs(F.bonnet_region(x, y, z)) < .0060)] = SEAL
    m[F.wheelhouse(x, y, z) > -.008] = BLACK
    m[(so > -.010) & (z < F.floor_z(x) + .006)] = BLACK
    rim = inner & ~(front & ((lamp < .008) | (grille < .008) | (mesh_ < .010) | (fog < .010) | (slot < .008))) & ~(back & ((F.pocket_sd(y, z) < .012) | (F.foot_sd(y, z) < .008)))
    m[rim] = TRIM
    m[rim & (x > .95) & (z > 1.02)] = PAINT       # under the bonnet
    # The cut edges round the glass are dark, so no pale lining shows along them.
    m[(x > .2) & (z > 1.2) & (so < -.002) & (np.abs(F.screen_cut(x, y, z)) < .012)] = SEAL
    m[side & (z > 1.2) & (so < -.002) & (np.abs(F.windows(x, y, z)) < .008)] = SEAL
    # Gap walls are dark right through, so nothing pale shows in a shut line.
    for ol in (F.FRONT_DOOR, F.REAR_DOOR):
        m[(so < -.0014) & (so > -.034) & (ay > .40) & (np.abs(F.rounded(x, z, *ol)) < .0075)] = SEAL
    m[(so < -.0012) & (so > -.034) & (x > .85) & (z > .72) & (np.abs(F.bonnet_region(x, y, z)) < .0075)] = SEAL
    m[(so < -.0014) & (so > -.034) & back & (np.abs(F.tailgate_region(x, y, z)) < .0075)] = SEAL
    return m


ONLY = set(sys.argv[3].split(',')) if len(sys.argv) > 3 else None


def want(k):
    return ONLY is None or k in ONLY


if want('body'):
    polygonise('Body', F.body, (-2.39, -.99, .22), (2.27, .99, 1.88), skin)

if want('lids'):
    polygonise('Bonnet', F.lid('Bonnet'), (.76, -.90, 1.04), (2.20, .90, 1.29), skin)
    polygonise('Tailgate', F.lid('Tailgate'), (-2.39, -.72, .57), (-1.80, .72, 1.84), skin)

AMBER, CLEAR, RED, DARK = 7, 8, 9, 10

# Fields of the tail lamp, in (y, z) from behind.
GLOW = F.poly_yz([(.600, 1.692), (.640, 1.682), (.668, 1.645), (.685, 1.560), (.700, 1.470), (.714, 1.408), (.738, 1.354), (.780, 1.308), (.822, 1.268), (.830, 1.240), (.830, 1.207), (.766, 1.207), (.764, 1.236), (.744, 1.262), (.696, 1.266), (.683, 1.300), (.668, 1.362), (.650, 1.470), (.624, 1.590)], .004)
WEDGE = F.poly_yz([(.694, 1.207), (.756, 1.207), (.754, 1.234), (.738, 1.252), (.694, 1.255)], .003)
BAR = F.poly_yz([(.692, 1.170), (.828, 1.172), (.832, 1.199), (.692, 1.197)], .003)
LOW = F.poly_yz([(.694, 1.094), (.816, 1.100), (.826, 1.160), (.694, 1.158)], .006)


def tail_glow(x, y, z):
    """Red light guide with a darker dotted line along its outer edge."""
    ay = np.abs(y)
    m = np.full(x.shape, RED)
    g = GLOW(y, z)
    m[(g > -.0115) & (g < -.0085) & (np.sin(z * 2 * np.pi / .021) > -.35) & (z > 1.28)] = DARK
    return m


def fixed_glass(x, y, z):
    g = np.maximum(F.windows(x, y, z) - .003, -1.90 - x)      # the rear window goes with the tailgate
    for ol, sign in F.DOORS.values():
        g = np.maximum(g, F.GAP - F.door_region(x, y, z, ol, sign))
    return g


glass_mat = lambda x, y, z: np.full(x.shape, GLASS)
if want('glass'):
    patch('Glass', .0085, fixed_glass, (-1.90, -.90, 1.24), (.95, .90, 1.75), glass_mat)
    patch('Tailgate glass', .0140, lambda x, y, z: F.backlight_cut(x, y, z) - .003, (-2.36, -.70, 1.28), (-1.90, .70, 1.74), glass_mat)
for name, (ol, sign) in F.DOORS.items():
    if not want(name[-2:]):
        continue
    xs = ol[0][:, 0]
    ylo, yhi = (.55, .99) if sign > 0 else (-.99, -.55)
    lo, hi = (xs.min() - .03, ylo, .28), (xs.max() + .03, yhi, 1.79)
    polygonise(name, F.door(name), lo, hi, skin)
    patch(name + ' glass', .0085, lambda x, y, z, o=ol, s=sign: np.maximum(
        F.side_windows(x, y, z) - .003, F.door_region(x, y, z, o, s) + F.GAP), lo, hi, glass_mat)

if want('lamps'):
    keep, H = H, min(H, .004)
    for s, sy in (('L', 1), ('R', -1)):
        ys = lambda a, b: (a, b) if sy > 0 else (-b, -a)
        a, b = ys(.46, .97)
        lo, hi = (1.60, a, .84), (2.22, b, 1.11)
        full = lambda k: (lambda x, y, z: np.full(x.shape, k))
        patch('Headlamp lens ' + s, .0005, lambda x, y, z: F.headlamp_sd(x, y, z) + .0025, lo, hi, full(GLASS))
        patch('Headlamp back ' + s, .0780, lambda x, y, z: F.headlamp_sd(x, y, z) + .0030, lo, hi, full(DARK))
        a, b = ys(.50, .88)
        rl, rh = (-2.36, a, 1.05), (-1.80, b, 1.73)
        inside = lambda x, y, z: F.tail_sd(x, y, z) + .0025
        patch('Tail lamp glass ' + s, .0090, inside, rl, rh, full(DARK))
        patch('Tail lamp ' + s, .0015, lambda x, y, z: np.maximum(np.minimum(GLOW(y, z), 1.), inside(x, y, z)), rl, rh, tail_glow)
        patch('Tail lamp brake ' + s, .0020, lambda x, y, z: np.maximum(np.minimum(WEDGE(y, z), LOW(y, z)), inside(x, y, z)), rl, rh, full(RED))
        patch('Tail lamp bar ' + s, .0005, lambda x, y, z: np.maximum(BAR(y, z), inside(x, y, z)), rl, rh, full(CLEAR))
    H = keep

# Wheel: five dark blades and, between them, openings whose rim is cut bright. Traced on a square-on photograph.
# Local axes: u to the right as seen from outside, v up, w outwards along the axle.
RIM = .2540


def sector(u, v):
    """Radius, and the angle in degrees from the nearest blade, 0 to 72 against the clock."""
    return np.hypot(u, v), (np.degrees(np.arctan2(v, u)) - 8.) % 72.


_w = [(.64, 13.5), (.885, 27), (.925, 40), (.915, 57), (.80, 61.5), (.50, 59), (.355, 47), (.340, 34), (.43, 20)]
WINDOW = np.array([(r * RIM * np.cos(np.radians(a + 8)), r * RIM * np.sin(np.radians(a + 8))) for r, a in _w])


def windows5(u, v):
    d = None
    for k in range(5):
        c, s = np.cos(2 * np.pi * k / 5), np.sin(2 * np.pi * k / 5)
        q = F.rounded(u * c - v * s, u * s + v * c, *F.outline(WINDOW, .004))
        d = q if d is None else np.minimum(d, q)
    return d


def wheel_face(r):
    return .0530 + .0140 * F.sstep(.03, .19, r) - .003 * F.sstep(.230, .255, r)


def bright(u, v):
    r, a = sector(u, v)
    edge = 6.5 + 1.2 * F.sstep(.25, .15, r)
    return (a > edge) & (a < 64.) & (r > .60 * RIM) & ((a < 40) | (r > .74 * RIM))


def wheel(u, v, w):
    r, a = sector(u, v)
    down = wheel_face(r) - w
    win = windows5(u, v)
    arc_ = np.minimum(np.abs((a + 36) % 72 - 36), 90) * np.pi / 180 * r          # distance from the blade's middle line
    sink = .0035 * F.sstep(.0, 1.0, np.where((a > 6.5) & (a < 64), 0., 1.)) * F.sstep(.10, .12, r)
    sink = sink + .0050 * np.exp(-(arc_ / .0045) ** 2) * F.sstep(.075, .10, r) * F.sstep(.252, .235, r)
    sink = np.maximum(sink, .016 * F.sstep(.066, .054, r))
    f = F.smax(sink - down, down - (.042 - .010 * F.sstep(.06, .20, r)), .003) * .80
    f = F.smax(f, -(win + np.clip(down, 0, .05) * .34), .0025)
    f = np.maximum(f, r - RIM)
    for k in range(5):
        c, s = np.cos(2 * np.pi * k / 5 + np.radians(44)), np.sin(2 * np.pi * k / 5 + np.radians(44))
        f = F.smax(f, -np.maximum(np.hypot(u - .0535 * c, v - .0535 * s) - .0140, down - .028), .002)
    return f


def wheel_mat(u, v, w):
    r, a = sector(u, v)
    m = np.full(u.shape, BLACK)
    m[bright(u, v) & (windows5(u, v) > .0008) & (wheel_face(r) - w < .0024)] = CHROME
    return m


if want('wheel'):
    keep, H = H, .0018
    polygonise('Wheel', wheel, (-.257, -.257, .008), (.257, .257, .072), wheel_mat)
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


side = lambda x, z: on((x, 1.1, z), (0, -1, 0))
ahead = lambda y, z: on((2.4, y, z), (-1, 0, 0))
behind = lambda y, z: on((-2.5, y, z), (1, 0, 0))
above = lambda x, y: on((x, y, 2.1), (0, 0, -1))
line = lambda a, b, n: [(a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t) for t in np.linspace(0, 1, n)]


def belt():
    """The bright strip under the side glass and round the rear quarter: its two edges, one stretch for each door and one for the body."""
    low = np.array(F.arc(F._BELT, .008)[:-1] + F.arc(F._CHROME, .008))
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(low, axis=0), axis=1))]
    t = np.linspace(0, d[-1], 1500)
    low = np.stack([np.interp(t, d, low[:, k]) for k in (0, 1)], 1)
    k = np.r_[np.ones(40) / 40]
    g = np.gradient(low, axis=0)
    g = np.stack([np.convolve(np.pad(g[:, i], 20, mode='edge'), k, 'same')[20:-20] for i in (0, 1)], 1)
    g /= np.linalg.norm(g, axis=1, keepdims=True)
    inward = np.stack([g[:, 1], -g[:, 0]], 1)
    wide = np.interp(t / d[-1], [0, .02, .70, .78, .90, .93, .985, 1.], [.008, .0135, .0135, .017, .019, .024, .026, .006])[:, None]
    up = low + inward * wide
    if not F.sd_poly(up[700:701, 0], up[700:701, 1], F.DLO)[0] < 0:
        up = low - inward * wide
    parts = {}
    for name, ol in (('front', F.FRONT_DOOR), ('rear', F.REAR_DOOR), ('body', None)):
        cut = []
        dd = [F.rounded(low[:, 0], low[:, 1], *o) for o in (F.FRONT_DOOR, F.REAR_DOOR)]
        keep_ = (F.rounded(low[:, 0], low[:, 1], *ol) < -.0035) if ol else (np.minimum(*dd) > .0035) & (low[:, 0] < -1.0)
        i = np.flatnonzero(keep_)
        for e in (low, up):
            cut.append([side(*e[j]) for j in np.linspace(i[0], i[-1], 90).round().astype(int)])
        parts[name] = cut
    return parts


anchors = {
    'belt': belt(),
    'handle_front': side(*F.HANDLES[0]), 'handle_rear': side(*F.HANDLES[1]), 'lock': side(-.190, 1.108),
    'hinge_front': side(.790, .75), 'hinge_rear': side(-.285, .75),
    'mirror': side(.660, 1.240), 'badge': ahead(0, .982), 'plate_front': ahead(0, .500), 'plate_rear': behind(0, .987),
    'badge_rear': behind(0, 1.130), 'name': [behind(y, 1.212) for y in np.linspace(-.395, -.605, 12)], 'explor': [behind(y, .812) for y in np.linspace(.600, .365, 12)],
    'gate_handle': behind(.478, 1.208), 'stop': behind(0, 1.722), 'plate_lamps': [behind(y, 1.066) for y in (.13, -.13)], 'camera_rear': behind(0, 1.066),
    'wiper': [[above(.866, -.480), above(.80, .02)], [above(.922, .075), above(.80, .50)]],
    'blade': [[on((1.7, y, z), (-1, 0, 0)) for y, z in q] for q in (line((-.350, 1.318), (.250, 1.322), 5), line((.215, 1.322), (.640, 1.322), 5))],
    'rear_wiper': [behind(-.010, 1.330), behind(.20, 1.40)], 'rear_blade': [behind(y, z) for y, z in line((.030, 1.392), (.330, 1.398), 5)],
    'fog': [ahead(y, z) for y, z in ((.645, .650), (.640, .600))],
    'drl_fog': [ahead(y, z) for y, z in F.arc([(.606, .682), (.690, .697), (.755, .698), (.788, .688), (.799, .660), (.799, .600), (.795, .565), (.774, .543), (.720, .535), (.650, .533)], .008)],
    'grille': [[ahead(y, z) for y in np.linspace(-.94, .94, 189)] for z in np.linspace(.30, 1.09, 80)],
    'bright': [ahead(y, z) for y, z in F.arc([(.515, 1.048), (.470, 1.056), (.415, 1.0615), (.300, 1.063), (0., 1.064), (-.300, 1.063), (-.415, 1.0615), (-.470, 1.056), (-.515, 1.048)], .012)],
    'grille_rim': [ahead(*p) for p in F.outline_points(F.GRILLE, r=.010)],
    'flash': [ahead(y, z) for y, z in line((.815, .926), (.640, .888), 24)],
    'chrome_rear': [behind(y, z) for y, z in F.arc([(.535, .496), (.660, .497), (.700, .510), (.716, .545), (.718, .584), (.700, .596), (.55, .5975), (.30, .598), (0, .598), (-.30, .598), (-.55, .5975), (-.700, .596), (-.718, .584), (-.716, .545), (-.700, .510), (-.660, .497), (-.535, .496)], .012)],
    'foot': [behind(y, .547) for y in (.640, .545)],
    'rails': [[above(x, .590) for x in np.linspace(.12, -1.68, 40)]], 'antenna': above(-1.735, 0), 'sky_split': [above(-.640, y) for y in np.linspace(-.42, .42, 15)],
    'step': [side(x, .40) for x in (-.80, 0, .80)], 'hood_front': ahead(0, 1.075), 'bumpers': [above(1.6, .55), above(1.6, -.55)],
}
(out / 'anchors.json').write_text(json.dumps(anchors, indent=1))

# Contact shadow: occupancy below the sills, blurred more the higher it sits.
G = .01
gx, gy = np.arange(-3.4, 3.4, G), np.arange(-1.8, 1.8, G)
shade = np.zeros((len(gy), len(gx)))
yy = gy[:, None]
for z in np.arange(.26, .9, .04):
    occ = (F.solid(gx[None, :], gy[:, None], z) < 0).astype(float)
    shade += gaussian_filter(occ, (z * .55 + .03) / G) * np.exp(-(z - .26) / .28) * .22
for sx in (1, -1):
    for sy in (1, -1):
        tyre = ((np.abs(gx[None, :] - F.AXLES[0 if sx > 0 else 1]) < .165) & (np.abs(gy[:, None] - sy * F.TRACK_Y[0 if sx > 0 else 1]) < .125)).astype(float)
        shade += gaussian_filter(tyre, .05 / G) * .9 + gaussian_filter(tyre, .016 / G) * .6
shade = np.clip(shade, 0, 1)
img = (255 * (1 - shade) ** 1.0).astype(np.uint8)
iio.imwrite(out / 'ground.png', img)
print('ground.png', img.shape)
