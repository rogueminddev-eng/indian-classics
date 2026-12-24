"""Seat small fixings on the surface behind them, so none float or sink."""
import bmesh
import bpy
from mathutils import Vector
from mathutils.bvhtree import BVHTree


def settle(name, normal, stand=.0, reach=.030, only=None):
    """Move each separate piece of an object along the normal until its base meets the surface behind it.

    stand: how far the piece's outer end should clear the surface; 0 keeps the piece's own height above its middle.
    """
    ob = bpy.data.objects[name]
    n = Vector(normal).normalized()
    vs, ps = [], []
    for o in bpy.data.objects:
        if o.type != 'MESH' or o is ob or (only and o.name not in only):
            continue
        k = len(vs)
        vs += [o.matrix_world @ v.co for v in o.data.vertices]
        ps += [[k + i for i in p.vertices] for p in o.data.polygons]
    tree = BVHTree.FromPolygons(vs, ps)
    bm = bmesh.new()
    bm.from_mesh(ob.data)
    inv = ob.matrix_world.to_3x3().inverted()
    left, moved, lost = set(bm.verts), [], 0
    while left:
        todo, piece = [left.pop()], []
        while todo:
            v = todo.pop()
            piece.append(v)
            for e in v.link_edges:
                w = e.other_vert(v)
                if w in left:
                    left.remove(w)
                    todo.append(w)
        pts = [ob.matrix_world @ v.co for v in piece]
        mid = sum(pts, Vector()) / len(pts)
        top = max(p.dot(n) for p in pts)
        face = mid + n * (top - mid.dot(n))
        hit = tree.ray_cast(face + n * reach, -n, 2 * reach + .02)[0]
        if hit is None:
            lost += 1       # nothing behind it to hold on to: leave it out
            for v in piece:
                bm.verts.remove(v)
            continue
        height = stand or .0045
        d = hit.dot(n) + height - top
        for v in piece:
            v.co += inv @ (n * d)
        moved.append(round(d * 1000, 1))
    bm.to_mesh(ob.data)
    bm.free()
    print('SETTLED', name, 'mm', moved, 'left out', lost)
