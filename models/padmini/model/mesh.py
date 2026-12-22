"""Polygonise the Padmini field into named parts for BlenderCLI.

python3 mesh.py OUT_DIR [voxel_m]

Writes one .npz per part (vertices, faces, per-vertex material ids), an
anchors.json of surface points used to place trim, and ground.png, a soft
contact shadow derived from the same field.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter
from skimage.measure import marching_cubes
import imageio.v3 as iio

import field as F

out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
H = float(sys.argv[2]) if len(sys.argv) > 2 else .005

PAINT, TRIM, SEAL, CHROME, BLACK, GLASS, ROOF = range(7)


def sample(fn, lo, hi):
    xs, ys, zs = (np.arange(a, b + H, H) for a, b in zip(lo, hi))
    vol = np.empty((len(xs), len(ys), len(zs)), np.float32)
    Y, Z = ys[None, :, None], zs[None, None, :]
    for i in range(0, len(xs), 24):
        X = xs[i:i + 24, None, None]
        vol[i:i + 24] = fn(X, Y, Z)
    return vol, np.array([xs[0], ys[0], zs[0]])


def chunked(fn, p, n=200000):
    return np.concatenate([fn(p[i:i + n, 0], p[i:i + n, 1], p[i:i + n, 2]) for i in range(0, len(p), n)])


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
    fn = lambda x, y, z: F.solid(x, y, z) + F.SHELL * .45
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


def skin(x, y, z):
    m = np.full(x.shape, PAINT)
    inner = F.solid(x, y, z) < -F.SHELL * .5
    # The cuts are drawn in projection (side windows along y, screen and backlight
    # along x). Dividing by the normal's share along that axis turns the projected
    # distance into distance across the skin, so trim bands keep their width where
    # the skin curves away into the roof or round the pillars.
    e = .003
    g = np.stack([F.solid(x + e, y, z) - F.solid(x - e, y, z),
                  F.solid(x, y + e, z) - F.solid(x, y - e, z),
                  F.solid(x, y, z + e) - F.solid(x, y, z - e)])
    g /= np.linalg.norm(g, axis=0) + 1e-12
    side = np.minimum(np.minimum(F.side_cut(x, y, z, F.FRONT_WINDOW), F.side_cut(x, y, z, F.REAR_WINDOW)),
                      F.side_cut(x, y, z, F.VENT_WINDOW))
    ends = np.minimum(F.screen_cut(x, y, z), F.backlight_cut(x, y, z))
    side_w = side / np.maximum(np.abs(g[1]), .3)
    ends_w = ends / np.maximum(np.abs(g[0]), .3)
    w = np.minimum(side_w, ends_w)
    # Thin bright frames round the door glass; the screen and backlight sit in black
    # rubber with a bright moulding outside it.
    m[(side_w < .021) & (side_w >= .0075) & (ends_w > .026)] = CHROME
    m[(ends_w < .022) & (ends_w >= .010)] = CHROME
    m[(ends_w < .010) & (ends_w >= -.002)] = SEAL
    # The roof panel above the drip rails takes its own colour (a taxi's yellow top).
    roof = (z > 1.3) & (ends_w > .022) & (x < .6) & (x > -1.15) & ((g[2] > .64) | ((z > 1.335) & (np.abs(g[0]) > .3) & (np.abs(y) < .57)))
    m[roof] = ROOF
    # Shut lines of the bonnet and boot lid, which run along the valleys beside the wings.
    ay, t = np.abs(y), .0045
    BS = F.seam_y(F.design_x(x))
    xr = .952 - .22 * np.minimum(ay / .51, 1.2) ** 2.5     # the bonnet's rear edge curves round the foot of the screen
    bonnet = ((np.abs(ay - BS) < t) & (x > xr) & (z > .84) & (g[2] > .4)) | \
             ((np.abs(x - xr) < t * 1.2) & (ay < BS) & (z > .9)) | \
             ((np.abs(z - .795) < t) & (ay < BS) & (x > 1.68) & (g[0] > .3))
    boot = ((np.abs(ay - BS) < t) & (x < -1.27) & (z > .55) & ((g[2] > .3) | (g[0] < -.3))) | \
           ((np.abs(x + 1.27) < t) & (ay < BS) & (z > .9)) | \
           ((np.abs(z - .545) < t) & (ay < BS) & (F.design_x(x) < -1.95) & (g[0] < -.4))
    # Fuel filler flap on the left rear wing.
    flap = (y > .5) & (np.abs(F.rbox2(x + 1.655, z - .688, .078, .078, .03)) < .0022)
    # The joint between the front panel and each front wing, down from the end of the chrome strip.
    joint = (np.abs(x - 1.662 - .055 * (z - .4)) < .0028) & (z < F.crease(1.7) - .008) & (ay > .45) & (np.abs(g[1]) > .5)
    m[bonnet | boot | flap | joint] = SEAL
    m[np.abs(np.minimum(side_w + .0015, ends_w)) < .009] = SEAL
    recess = (x > F.NOSE_X - .07) & (F.grille_sd(y, z) < .006)
    m[recess] = BLACK
    m[F.wheelhouse(x, y, z) > -.009] = BLACK
    m[inner] = TRIM
    return m


def const(value):
    return lambda x, y, z: np.full(x.shape, value)


box_lo, box_hi = (-2.14, -.8, .24), (1.86, .8, 1.5)
polygonise('Body', F.body, box_lo, box_hi, skin)
def fixed_glass(x, y, z):
    g = F.windows(x, y, z) + .004
    for outline, sign in F.DOORS.values():
        g = np.maximum(g, F.GAP - F.door_region(x, y, z, outline, sign))
    return g


sheet('Glass', fixed_glass, (-1.4, -.76, .98), (.98, .76, 1.48))
for name, (outline, sign) in F.DOORS.items():
    xs = [p[0] for p in outline[0]]
    ylo, yhi = (.3, .8) if sign > 0 else (-.8, -.3)
    lo, hi = (min(xs) - .05, ylo, .3), (max(xs) + .05, yhi, 1.48)
    polygonise(name, F.door(name), lo, hi, skin)
    sheet(name + ' glass', lambda x, y, z, o=outline, s=sign: np.maximum(
        F.windows(x, y, z) + .004, F.door_region(x, y, z, o, s) + F.GAP), lo, hi)


def bumper_path(sign, step=.01):
    """Centre line of a bumper bar in plan, as a smooth run of points from one
    side return round the end of the car to the other."""
    from skimage.measure import find_contours
    fx, end, zc = F.BUMPER[sign]
    G = .002
    xs = np.arange(min(fx, end) - .1, max(fx, end) + .1, G)
    ys = np.arange(-1.0, 1.0 + G, G)
    X, Y = np.meshgrid(xs, ys, indexing='ij')
    u, ay = sign * X, np.abs(Y)
    g = F.smax(u - (sign * fx - .03 * (ay / .73) ** 2), ay - F.BUMPER_SIDE[sign], .16)
    c = max(find_contours(g, 0), key=len)
    p = np.stack([xs[0] + c[:, 0] * G, ys[0] + c[:, 1] * G], 1)
    p = p[sign * p[:, 0] >= sign * end]
    p = p[np.argsort(np.arctan2(p[:, 1], sign * (p[:, 0] - sign * 1.0)))]
    d = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
    s = np.linspace(0, d[-1], int(d[-1] / step) + 1)
    return np.stack([np.interp(s, d, p[:, 0]), np.interp(s, d, p[:, 1])], 1).round(5).tolist()

# Points on the skin where BlenderCLI attaches lamps, mirrors and handles.
S = F.solid
anchors = {
    'tail_lamp': F.surface(S, (-2.4, F.TAIL_Y, F.TAIL_Z), (1, 0, 0)),
    'reverse': F.surface(S, (-2.4, .53, .60), (1, 0, 0)),
    'mirror': F.surface(S, (.585, 1.1, 1.02), (0, -1, 0)),
    'handle_front': F.surface(S, (-.112, 1.1, .908), (0, -1, 0)),
    'handle_rear': F.surface(S, (-.9, 1.1, .903), (0, -1, 0)),
    'hinge_front': F.surface(S, (.687, 1.1, .7), (0, -1, 0)),
    'hinge_rear': F.surface(S, (-.231, 1.1, .7), (0, -1, 0)),
    'indicator': F.surface(S, (2.4, .535, .584), (-1, 0, 0), length=1.0, steps=200),
    'wiper': [F.surface(S, (1.2, y, 1.04), (-1, 0, 0), length=1.0, steps=200) for y in (.03, .42, -.44, -.05)],
    'plate_rear': F.surface(S, (-2.6, 0, .72), (1, 0, 0), length=1.0),
    'boot_top': F.surface(S, (-1.9, 0, 1.4), (0, 0, -1)),
    'bonnet_front': F.surface(S, (1.75, 0, 1.4), (0, 0, -1)),
    'repeater': F.surface(S, (1.607, 1.1, .752), (0, -1, 0)),
    'flap': F.surface(S, (-1.655, 1.1, .688), (0, -1, 0)),
}
def normal(p, e=.003):
    x, y, z = p
    g = np.array([S(x + e, y, z) - S(x - e, y, z), S(x, y + e, z) - S(x, y - e, z), S(x, y, z + e) - S(x, y, z - e)], float)
    return (g / np.linalg.norm(g)).round(4).tolist()


def shoulder(x, rise=.64):
    """Point on the cabin side where the skin turns from the side into the roof:
    the first height whose normal leans up by more than asin(rise)."""
    for z in np.arange(1.30, 1.47, .003):
        ys = np.linspace(1.0, 0, 400)
        v = S(np.full_like(ys, x), ys, np.full_like(ys, z))
        i = np.argmax(v < 0)
        if v[i] >= 0:
            return None
        p = [x, float(ys[i]), float(z)]
        n = normal(p)
        if n[2] / np.hypot(n[1], n[2]) > rise:
            return p + n
    return None


# Chrome sill mouldings along the bottom of each door.
for key, x0, x1 in (('sill_front', .66, -.175), ('sill_rear', -.24, -.70)):
    pts = []
    for x in np.linspace(x0, x1, 12):
        p = F.surface(S, (x, 1.1, .376), (0, -1, 0))
        pts.append(p + normal(p))
    anchors[key] = pts
anchors['gutter'] = [q for q in (shoulder(x) for x in np.linspace(.40, -.84, 42)) if q and q[2] > 1.352]
# The chrome strip along the side crease, in four pieces split at the shut lines.
for key, x0, x1 in (('strip_wing_f', 1.728, .706), ('strip_door_f', .684, -.194), ('strip_door_r', -.224, -.992),
                    ('strip_wing_r', -1.018, -1.965)):
    pts = []
    for x in np.linspace(x0, x1, max(6, int(abs(x1 - x0) / .02))):
        p = F.surface(S, (x, 1.1, float(F.crease(F.design_x(x)))), (0, -1, 0))
        pts.append(p + normal(p))
    anchors[key] = pts
# Louvred vent panel on each C-pillar, between the rear door glass and the backlight.
louvre = []
for z in np.linspace(1.055, 1.24, 6):
    xf = -1.012 + .137 * (z - 1.0) / .358 - .014
    xb = F.C_BASE[0] + (F.C_TOP[0] - F.C_BASE[0]) * (z - F.C_BASE[1]) / (F.C_TOP[1] - F.C_BASE[1]) + .006
    louvre.append([F.surface(S, (x, 1.1, z), (0, -1, 0)) + normal(F.surface(S, (x, 1.1, z), (0, -1, 0))) for x in (xf, xb)])
anchors['louvre'] = louvre
for k in ('repeater', 'tail_lamp', 'reverse', 'plate_rear', 'flap'):
    anchors[k + '_n'] = normal(anchors[k])
anchors['xmap'] = [F._XD[::10].round(5).tolist(), F._XA[::10].round(5).tolist()]
anchors['bumper_front'] = bumper_path(1)
anchors['bumper_rear'] = bumper_path(-1)
(out / 'anchors.json').write_text(json.dumps(anchors, indent=1))
print(json.dumps({k: v for k, v in anchors.items() if k not in ('xmap', 'bumper_front', 'bumper_rear')}))

# Contact shadow: occupancy below the sills, blurred more the higher it sits.
G = .01
gx, gy = np.arange(-3.2, 3.2, G), np.arange(-1.6, 1.6, G)
shade = np.zeros((len(gy), len(gx)))
for z in np.arange(.27, .9, .04):
    occ = (F.solid(gx[None, :], gy[:, None], z) < 0).astype(float)
    shade += gaussian_filter(occ, (z * .55 + .03) / G) * np.exp(-(z - .27) / .28) * .22
for sx in (1, -1):
    for sy in (1, -1):
        tyre = ((np.abs(gx[None, :] - F.AXLES[0 if sx > 0 else 1]) < .18) & (np.abs(gy[:, None] - sy * F.TRACK_Y) < .068)).astype(float)
        shade += gaussian_filter(tyre, .05 / G) * .9 + gaussian_filter(tyre, .016 / G) * .6
shade = np.clip(shade, 0, 1)
img = (255 * (1 - shade) ** 1.0).astype(np.uint8)
iio.imwrite(out / 'ground.png', img)
print('ground.png', img.shape)
