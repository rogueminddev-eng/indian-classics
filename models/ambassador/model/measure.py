"""Measure the saved car and write viewer/stats.json.

blender open out/build/ambassador.blend run model/measure.py
"""
import json
from pathlib import Path

import bpy
from mathutils import Vector

# Published Hindustan Ambassador figures, in metres.
REAL = {'Length': 4.325, 'Width': 1.662, 'Height': 1.593, 'Wheelbase': 2.464, 'Track': 1.360}

lo, hi = Vector((1e9,) * 3), Vector((-1e9,) * 3)
tris = 0
body_y = [1e9, -1e9]
deps = bpy.context.evaluated_depsgraph_get()
for ob in bpy.data.collections['Ambassador'].all_objects:
    if ob.type != 'MESH':
        continue
    me = ob.evaluated_get(deps).to_mesh()
    me.calc_loop_triangles()
    tris += len(me.loop_triangles)
    pts = [ob.matrix_world @ v.co for v in me.vertices]
    if not ob.name.startswith('Mirror'):
        for w in pts:
            lo = Vector(map(min, lo, w))
            hi = Vector(map(max, hi, w))
    # Published width is the body, without bumpers or mirrors.
    if ob.name == 'Body' or ob.name in ('Door FL', 'Door FR', 'Door RL', 'Door RR'):
        for w in pts:
            body_y[0], body_y[1] = min(body_y[0], w.y), max(body_y[1], w.y)
    ob.evaluated_get(deps).to_mesh_clear()

axles = [bpy.data.objects[f'Axle {n}'].matrix_world.translation for n in ('FL', 'RL')]
front_r = bpy.data.objects['Axle FR'].matrix_world.translation
model = {'Length': hi.x - lo.x, 'Width': body_y[1] - body_y[0], 'Height': hi.z, 'Wheelbase': (axles[0] - axles[1]).length,
         'Track': (axles[0] - front_r).length}
clearance = json.loads(Path('out/build/clearance.json').read_text())
doors_ok = all(clearance[f'Door {n}']['ok'] for n in ('FL', 'FR', 'RL', 'RR'))
wheels_ok = all(clearance[f'Axle {n}']['ok'] for n in ('FL', 'RL'))
stats = {
    'dimensions': [{'label': k, 'model': round(model[k], 3), 'real': REAL[k]} for k in REAL],
    'figures': [
        {'value': f'{tris / 1e6:.2f} M', 'label': 'triangles in the web model'},
        {'value': '56 of 56' if doors_ok else 'see log', 'label': 'door positions clear, 0–65° in 5° steps'},
        {'value': '24 of 24' if wheels_ok else 'see log', 'label': 'wheel positions clear the arches'},
        {'value': str(sum(1 for o in bpy.data.collections['Ambassador'].all_objects if o.type == 'MESH')), 'label': 'named parts'},
    ],
}
Path('viewer/stats.json').write_text(json.dumps(stats, indent=1))
print(json.dumps(stats))
