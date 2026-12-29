"""Polygonise the Tata Harrier field into named parts for BlenderCLI.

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
from skimage.measure import find_contours, marching_cubes
import imageio.v3 as iio

import field as F

out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
H = float(sys.argv[2]) if len(sys.argv) > 2 else .005

PAINT, TRIM, SEAL, CHROME, BLACK, GLASS, PANEL = range(7)      # PANEL: the charcoal plastic of sills and bumpers
AMBER, CLEAR, RED, DARK = 7, 8, 9, 10
UNDER, TOP, GREY, GLOSS = 11, 12, 13, 14      # TOP: the black upper body; GREY: the skid plates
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


def normals(fn, v, e=.0042):
    """Exact surface normals from the field's gradient, so the paint shades as one
    smooth surface however the mesh is later thinned out."""
    g = np.stack([chunked(fn, v + d) - chunked(fn, v - d) for d in np.eye(3) * e], 1)
    return (g / (np.linalg.norm(g, axis=1, keepdims=True) + 1e-12)).astype(np.float32)


def plain(v, e=.0070):
    """Height of each point over the plain skin, and that skin's own normal."""
    g = np.stack([chunked(F.lower_outer, v + d) - chunked(F.lower_outer, v - d) for d in np.eye(3) * e], 1)
    return chunked(F.lower_outer, v), g / (np.linalg.norm(g, axis=1, keepdims=True) + 1e-12), np.linalg.norm(g, axis=1) / (2 * e)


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
    # The paint stays level right up to its edge: the small step beside it belongs to the dark trim.
    trims = np.isin(m, (PANEL, TOP, GLOSS, GREY))
    at = np.flatnonzero((m[i0] == PAINT) & trims[i1] | (m[i1] == PAINT) & trims[i0])
    if len(at):
        h, g, slope = plain(nvert[at].astype(float))
        k = np.abs(h) < .0056
        nvert[at[k]] -= ((h / np.maximum(slope, .3))[:, None] * g)[k].astype(np.float32)
        ends = np.unique(np.where(m[i0[at]] == PAINT, i0[at], i1[at]))
        h, g, slope = plain(v[ends].astype(float))
        k = np.abs(h) < .0056
        v[ends[k]] -= ((h / np.maximum(slope, .3))[:, None] * g)[k].astype(np.float32)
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
    n, level = normals(fn, v), np.zeros(len(v), bool)
    if split:              # level paint shades as the plain skin does, whatever step or groove lies beside it
        flat = np.flatnonzero(np.abs(chunked(F.lower_outer, v)) < np.where(np.isin(mat, (TOP, GLOSS)), .0030, np.where(mat == PAINT, .0017, .0007)))
        if len(flat):
            n[flat], level[flat] = plain(v[flat].astype(float))[1], True
    np.savez_compressed(out / f'{name}.npz', v=v, f=f.astype(np.int32), m=mat.astype(np.uint8),
                        fm=fm.astype(np.uint8), n=n, level=level, fold=level & (chunked(lambda a, b, c: F.folds(a, b, c, True), v) > .0012))
    print(f'{name}: {len(v)} verts {len(f)} tris {time.time() - t:.1f}s', flush=True)


def pane(name, region, lo, hi):
    """Glass as one smooth sheet, coarse from the start: thinning it out afterwards folds triangles, which show as specks."""
    global H
    fine, H = H, .012
    try:
        patch(name, .0075, region, lo, hi, lambda x, y, z: np.full(np.shape(x), GLASS))
    finally:
        H = fine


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
    m[F.black_top_sd(x, y, z) < .0015] = TOP
    low = z < .93
    dark = low & (ay > .30) & (F.dark_low_sd(x, y, z) < 0) | (x > 1.85) & low & (F.dark_front_sd(x, y, z) < 0) | (x < -1.9) & low & (z < F.rear_low(ay))
    m[dark] = PANEL
    pod, podr = F.pod_sd(x, y, z), F.podr_sd(x, y, z)
    bar, band = F.bar_sd(x, y, z), F.band_sd(x, y, z)
    m[front & low & ((F.skid_front_sd(x, y, z) < 0))] = GREY
    m[back & low & (F.skid_rear_sd(x, y, z) < 0)] = GREY
    m[front & low & (F.chin_sd(x, y, z) < 0)] = GREY
    m[back & (z > 1.05) & (z < 1.27) & (band < .0005)] = GLOSS
    m[front & (z > .76) & (bar < .0008)] = GLOSS
    m[F.side_cut(x, y, z, F.DLO) < .0045] = GLOSS
    m[F.screen_edge(x, y, z) < .001] = GLOSS        # printed black border of the bonded glass
    m[(F.screen_edge(x, y, z) < .001) & (x > F.cowl_x(y) - .115)] = SEAL
    m[F.backlight_edge(x, y, z) < .001] = GLOSS
    m[(z > 1.55) & (F.sunroof_sd(x, y, z) < 0)] = GLOSS
    deep = so < -.0095
    m[front & low & (z > .46) & (pod < .0005)] = PANEL
    m[front & deep & (z > .76) & (F.mesh_sd(x, y, z) < .004)] = BLACK
    m[front & deep & (z < .70) & (z > .41) & (F.dark_front_sd(x, y, z) < .004)] = BLACK
    m[front & (so < -.0075) & (z > .74) & (z < .89) & (F.head_sd(x, y, z) < .006)] = DARK
    m[front & (so < -.0075) & (z > .48) & (z < .74) & (np.minimum(F.fogbox_sd(x, y, z), F.vent_sd(x, y, z)) < .006)] = BLACK
    m[(x > 1.05) & (z > .90) & (so < -.0012) & (np.abs(F.bonnet_region(x, y, z)) < .0038)] = SEAL        # the dark shut line
    m[back & (x < -1.75) & low & (podr < .0005)] = BLACK
    gap = (so < -.0014) & (so > -.012)            # shut lines read as thin dark lines, not as bright edges
    for ol in (F.FRONT_DOOR, F.REAR_DOOR):
        m[gap & (ay > .40) & (np.abs(F.rounded(x, z, *ol)) < .0040)] = SEAL
    m[gap & back & (np.abs(F.tailgate_region(x, y, z)) < .0040)] = SEAL
    m[F.wheelhouse(x, y, z) > -.007] = BLACK
    m[(z < .30) & (np.abs(x) < 1.0) & (ay < .80)] = BLACK
    hole = front & ((bar < .010) | (pod < .010) | (z < .70) & (F.dark_front_sd(x, y, z) < .010)) | back & ((band < .010) | (podr < .010) | dark)
    rim = inner & ~hole
    m[rim] = TRIM
    m[rim & (x > 1.12) & (z < 1.20)] = PAINT       # under the bonnet
    # Both walls of every gap and window are dark right through the panel, so no lit edge shows in them.
    walls = (so < -.0014) & (so > -.034)
    for ol in (F.FRONT_DOOR, F.REAR_DOOR):
        m[walls & (ay > .40) & (np.abs(F.rounded(x, z, *ol)) < .0075)] = SEAL
    m[walls & back & (np.abs(F.tailgate_region(x, y, z)) < .0075)] = SEAL
    m[walls & (np.abs(F.windows(x, y, z)) < .0100)] = SEAL
    m[(m == TRIM) & (x > .78) & (x < 1.12) & (ay > .55)] = SEAL
    # The frame round each doorway is dark, so that no pale edge shows with a door open.
    for ol in (F.FRONT_DOOR, F.REAR_DOOR):
        w = F.rounded(x, z, *ol)
        m[(so < -.0050) & (so > -.060) & (ay > .40) & (w > 0) & (w < .055) & ~((x > 1.0) & (z > .9))] = SEAL
    m[F.wheelhouse(x, y, z) > -.007] = BLACK
    return m


ONLY = set(sys.argv[3].split(',')) if len(sys.argv) > 3 else None


def want(k):
    return ONLY is None or k in ONLY


box_lo, box_hi = (-2.40, -1.00, .20), (2.29, 1.00, 1.75)
if want('body'):
    polygonise('Body', F.body, box_lo, box_hi, skin)

if want('lids'):
    polygonise('Bonnet', F.lid('Bonnet'), (1.10, -.86, F.BONNET_LOW - .01), (2.18, .86, 1.24), skin)
    polygonise('Tailgate', F.lid('Tailgate'), (-2.40, -.74, F.GATE_LOW - .02), (-1.60, .74, 1.74), skin)


def fixed_glass(x, y, z):
    g = np.maximum(F.windows(x, y, z) - .003, -1.66 - x)      # the rear window lifts with the tailgate
    for outline, sign in F.DOORS.values():
        g = np.maximum(g, F.GAP - F.door_region(x, y, z, outline, sign))
    return g


if want('glass'):
    pane('Glass', fixed_glass, (-1.60, -.90, 1.08), (1.36, .90, 1.68))
    pane('Tailgate glass', lambda x, y, z: F.backlight_cut(x, y, z) - .003, (-2.34, -.66, 1.28), (-1.72, .66, 1.58))
for name, (ol, sign) in F.DOORS.items():
    if not want(name[-2:]):
        continue
    xs = [p[0] for p in ol[0]]
    ylo, yhi = (.42, .99) if sign > 0 else (-.99, -.42)
    lo, hi = (min(xs) - .02, ylo, .36), (max(xs) + .02, yhi, 1.64)
    polygonise(name, F.door(name), lo, hi, skin)
    pane(name + ' glass', lambda x, y, z, o=ol, s=sign: np.maximum(
        F.side_windows(x, y, z) - .003, F.door_region(x, y, z, o, s) + F.GAP), lo, hi)

tail_mat = lambda x, y, z: np.where(np.minimum(F.line_sd(x, y, z), F.wing_sd(x, y, z)) < 0, RED, DARK)
if want('lamps'):
    flat = lambda k: (lambda x, y, z: np.full(x.shape, k))
    for s, sy in (('L', 1), ('R', -1)):
        one = lambda fn, sy=sy: (lambda x, y, z: np.maximum(fn(x, y, z), .0004 - sy * y))
        span = lambda a, b, sy=sy: (a, b) if sy > 0 else (-b, -a)
        a, b = span(-.012, .52)
        patch('Headlamp DRL ' + s, .0030, one(F.drl_mid_sd), (1.95, a, .94), (2.17, b, .995), flat(CLEAR))
        a, b = span(.44, .80)
        patch('Headlamp indicator ' + s, .0030, F.drl_out_sd, (1.65, a, .95), (2.12, b, 1.05), flat(CLEAR))
        a, b = span(.64, .86)
        patch('Headlamp lens ' + s, .0030, lambda x, y, z: F.head_sd(x, y, z) - .0010, (1.70, a, .74), (2.12, b, .87), flat(GLASS))
        off = lambda x, y, z: np.abs(y) - F.gate_y(z)
        a, b = span(.62, .97)
        patch('Tail lamp ' + s, .0010, lambda x, y, z: np.maximum(F.band_sd(x, y, z) + .0010, .0040 - off(x, y, z)), (-2.36, a, 1.05), (-1.62, b, 1.26), tail_mat)
        a, b = span(-.012, .70)
        patch('Tail lamp gate ' + s, .0010, one(lambda x, y, z: np.maximum(F.band_sd(x, y, z) + .0010, off(x, y, z) + .0060)), (-2.40, a, 1.05), (-1.95, b, 1.26), tail_mat)
        a, b = span(.77, .92)
        patch('Reflector ' + s, .0085, F.podr_red_sd, (-2.25, a, .66), (-1.85, b, .92), flat(RED))
        patch('Rear bumper lamp ' + s, .0080, F.podr_clear_sd, (-2.25, a, .69), (-1.85, b, .79), flat(CLEAR))

# Wheel: a dark alloy with five pairs of raised bars, an inlay of slanting ribs sunk between each pair, traced on the
# maker's square-on picture about its hub. Local axes: u to the right as seen from outside, v up, w outwards along the axle.
PX = .254 / 425
FLANGE = .0890
BAR_L = [(-112, 440), (-109, 250), (-94, 80), (-86, 50), (-70, 48), (-62, 90), (-22, 140), (-32, 230), (-34, 360), (-22, 440)]
BAR_R = [(52, 440), (52, 170), (66, 158), (88, 230), (94, 240), (91, 385), (84, 440)]
INLAY = [(-36, 440), (-36, 230), (-26, 145), (8, 128), (60, 160), (60, 440)]


def wheel_plan(u, v, pts, r=3.):
    """Distance to a shape repeated round the hub; drawn with the spoke pointing down."""
    d = None
    o = F.outline(np.array(pts, float) * PX, r * PX)
    for k in range(5):
        c, s = np.cos(2 * np.pi * k / 5), np.sin(2 * np.pi * k / 5)
        q = F.rounded(u * c - v * s, -(u * s + v * c), *o)
        d = q if d is None else np.minimum(d, q)
    return d


def wheel_face(r):
    return .0800 + .0090 * F.sstep(.03, .22, r)


def wheel(u, v, w):
    r = np.hypot(u, v)
    down = wheel_face(r) - w                                      # depth below the outer face
    bars = np.minimum(wheel_plan(u, v, BAR_L), wheel_plan(u, v, BAR_R))
    inlay = wheel_plan(u, v, INLAY)
    hub = np.minimum(r - .066, np.maximum(r - .100, bars))
    solid_ = np.minimum(np.minimum(bars, hub), .2470 - r)
    top = np.where(solid_ < 0, 0, .0045 * F.sstep(0, .0020, solid_) + .30 * np.maximum(solid_, 0))
    # The ribs climb across the inlay, about eleven millimetres apart.
    rib = 0.
    for k in range(5):
        c, s = np.cos(2 * np.pi * k / 5), np.sin(2 * np.pi * k / 5)
        a, b = u * c - v * s, -(u * s + v * c)
        near = (b > .05) & (np.abs(a) < .07)
        rib = np.where(near, .5 + .5 * np.sin(2 * np.pi * (b + .45 * a) / .0112), rib)
    sunk = .0125 - .0035 * rib * F.sstep(.0, -.004, inlay)
    keep = np.minimum(np.minimum(bars, inlay), np.minimum(hub, .2360 - r))
    top = np.where((inlay < .001) & (solid_ > 0), np.minimum(sunk, .0125), np.minimum(top, .020))
    f = F.smax(top - down, down - (.046 - .014 * F.sstep(.05, .22, r)), .003) * .62
    f = F.smax(f, keep - np.clip(down, 0, .04) * .12, .0025)
    f = np.maximum(f, r - .2525)
    for a in range(5):
        t = np.radians(90 + 72 * a)
        bolt = np.hypot(u - .0572 * np.cos(t), v - .0572 * np.sin(t)) - .0135
        f = F.smax(f, -np.maximum(bolt, down - .026), .002)
    return f


def wheel_mat(u, v, w):
    r = np.hypot(u, v)
    m = np.full(u.shape, CHROME)
    solid_ = np.minimum(np.minimum(wheel_plan(u, v, BAR_L), wheel_plan(u, v, BAR_R)), r - .066)
    m[(solid_ > .0004) & (r < .2360)] = BLACK
    return m


if want('wheel'):
    keep, H = H, .0026
    polygonise('Wheel', wheel, (-.256, -.256, .025), (.256, .256, .094), wheel_mat)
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


side = lambda x, z: on((x, 1.05, z), (0, -1, 0))
ahead = lambda y, z: on((2.4, y, z), (-1, 0, 0))
behind = lambda y, z: on((-2.5, y, z), (1, 0, 0))
above = lambda x, y: on((x, y, 2.1), (0, 0, -1))


def flap():
    pts, r = F.FUEL
    c, h = np.mean(pts, 0), (np.max(pts, 0) - np.min(pts, 0)) / 2 + r
    t = np.linspace(0, 2 * np.pi, 96, endpoint=False)
    sq = lambda v: np.sign(v) * np.abs(v) ** .30
    q = np.stack([c[0] + h[0] * sq(np.cos(t)), c[1] + h[1] * sq(np.sin(t))], 1)
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(np.r_[q, q[:1]], axis=0), axis=1))]
    u = np.linspace(0, d[-1], 96, endpoint=False)
    return [side(float(np.interp(a, d, np.r_[q[:, 0], q[0, 0]])), float(np.interp(a, d, np.r_[q[:, 1], q[0, 1]]))) for a in u]


ROW = lambda y0, y1, z, n: [behind(y, z) for y in np.linspace(y0, y1, n)]


# Where the joints start and end along their lines.
SEAM_F, SEAM_R = (0, 1.075), (.02, 1.07)


def sunroof_line():
    """The joint round the glass roof."""
    xs, ys = np.linspace(-1.6, .7, 461), np.linspace(-.7, .7, 281)
    X, Y = np.meshgrid(xs, ys, indexing='ij')
    q = max(find_contours(F.sunroof_sd(X, Y, np.full_like(X, 1.8)), 0), key=len)
    q = np.stack([np.interp(q[:, 0], range(461), xs), np.interp(q[:, 1], range(281), ys)], 1)
    d = np.r_[0, np.cumsum(np.hypot(*np.diff(q, axis=0).T))]
    s = np.linspace(0, d[-1], int(d[-1] / .02), endpoint=False)
    return [above(float(np.interp(t, d, q[:, 0])), float(np.interp(t, d, q[:, 1]))) for t in s]


def seam(p, a, b):
    """The thin joint between wing and bumper: points along its line, from the lamp to the arch."""
    p = np.array(p)
    return [side(*(p[0] + (p[1] - p[0]) * t)) for t in np.linspace(a, b, 14)]


anchors = {
    'sunroof': sunroof_line(),
    'seam_front': seam(F._SF, *SEAM_F), 'seam_rear': seam(F._SR, *SEAM_R),
    'flap': flap(),
    'nose': [[ahead(y, z) for y in np.linspace(-.80, .80, 161)] for z in np.linspace(.30, 1.0, 71)],
    'stern': [[behind(y, z) for y in np.linspace(-.66, .66, 67)] for z in np.linspace(.40, .60, 21)],
    'handle_front': side(*F.HANDLES[0]), 'handle_rear': side(*F.HANDLES[1]), 'lock': side(-.165, F.HANDLES[0][1] + .008),
    'hinge_front': side(.862, .70), 'hinge_rear': side(-.200, .70),
    'mirror': side(.640, 1.150), 'badge': ahead(0, .875), 'plate_front': ahead(0, .628),
    'badge_rear': behind(0, 1.137), 'camera_rear': behind(0, 1.095), 'plate_rear': behind(0, 1.020),
    'name': ROW(.275, -.275, .895, 15), 'side_name': [side(x, .697) for x in np.linspace(.735, .485, 15)],
    'stop': behind(0, 1.577), 'spoiler': [behind(y, 1.577) for y in np.linspace(-.14, .14, 9)],
    'wiper': [[above(1.218, .36), above(1.10, .1)], [above(1.200, -.36), above(1.10, -.5)]],
    'blade': [[above(x, y) for x, y in zip(np.linspace(a, b, 5), np.linspace(c, d, 5))] for a, b, c, d in ((1.185, 1.185, .33, -.32), (1.160, 1.010, -.36, -.68))],
    'rear_wiper': [behind(0, 1.318), behind(.14, 1.345)], 'rear_blade': [behind(y, z) for y, z in zip(np.linspace(.02, .315, 5), np.linspace(1.337, 1.352, 5))],
    'projector': ahead(.750, .805), 'fog_front': ahead(.772, .700), 'reflector_low': ahead(.79, .60),
    'vent_bars': [[ahead(y0, z), ahead(.826, z)] for y0, z in ((.752, .635), (.765, .612), (.778, .589), (.790, .566), (.802, .543), (.812, .521))],
    'sensor_front': ahead(.400, .655), 'sensors': [behind(.446, .630)],
    'antenna': above(-1.420, 0), 'sun_edge': above(.200, 0),
    'rail': [above(x, y) for x, y in ((.235, .545), (.16, .557), (.05, .565), (-.15, .573), (-.40, .578), (-.70, .580), (-1.0, .578), (-1.25, .572), (-1.45, .562), (-1.58, .550), (-1.64, .540))],
}
(out / 'anchors.json').write_text(json.dumps(anchors, indent=1))

# Contact shadow: occupancy below the sills, blurred more the higher it sits.
G = .01
gx, gy = np.arange(-3.2, 3.2, G), np.arange(-1.6, 1.6, G)
shade = np.zeros((len(gy), len(gx)))
for z in np.arange(.22, .9, .04):
    occ = (F.solid(gx[None, :], gy[:, None], z) < 0).astype(float)
    shade += gaussian_filter(occ, (z * .55 + .03) / G) * np.exp(-(z - .22) / .28) * .22
for sx in (1, -1):
    for sy in (1, -1):
        tyre = ((np.abs(gx[None, :] - F.AXLES[0 if sx > 0 else 1]) < .15) & (np.abs(gy[:, None] - sy * F.TRACK_Y[0 if sx > 0 else 1]) < .115)).astype(float)
        shade += gaussian_filter(tyre, .05 / G) * .9 + gaussian_filter(tyre, .016 / G) * .6
shade = np.clip(shade, 0, 1)
img = (255 * (1 - shade) ** 1.0).astype(np.uint8)
iio.imwrite(out / 'ground.png', img)
print('ground.png', img.shape)
