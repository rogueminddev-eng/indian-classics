"""Measure the saved motorcycle and write viewer/stats.json.

blender open out/build/hness.blend run model/measure.py
"""
import json
from pathlib import Path

import bpy
from mathutils import Vector

# Published Honda H'ness CB350 figures, in metres.
REAL = {'Length': 2.163, 'Width': .789, 'Height': 1.107, 'Wheelbase': 1.441, 'Ground clearance': .166}

lo, hi = Vector((1e9,) * 3), Vector((-1e9,) * 3)
tris = 0
low = 1e9
deps = bpy.context.evaluated_depsgraph_get()
for ob in bpy.data.collections['Honda Hness CB350'].all_objects:
    if ob.type != 'MESH':
        continue
    me = ob.evaluated_get(deps).to_mesh()
    me.calc_loop_triangles()
    tris += len(me.loop_triangles)
    pts = [ob.matrix_world @ v.co for v in me.vertices]
    # Mirrors are accessories and are left out of the published size.
    if 'Mirror' not in ob.name:
        for w in pts:
            lo = Vector(map(min, lo, w))
            hi = Vector(map(max, hi, w))
    # The lowest fixed point under the machine; wheels and chain apart.
    if ob.name != 'Chain' and not (ob.parent and ob.parent.name.startswith('Axle')):
        low = min(low, min(w.z for w in pts))
    ob.evaluated_get(deps).to_mesh_clear()

axles = [bpy.data.objects[f'Axle {n}'].matrix_world.translation for n in 'FR']
model = {'Length': hi.x - lo.x, 'Width': hi.y - lo.y, 'Height': hi.z, 'Wheelbase': (axles[0] - axles[1]).length, 'Ground clearance': low}
clearance = json.loads(Path('out/build/clearance.json').read_text())
ok = all(v['ok'] for v in clearance.values())
stats = {
    'dimensions': [{'label': k, 'model': round(model[k], 3), 'real': REAL[k]} for k in REAL],
    'figures': [
        {'value': f'{tris / 1e6:.2f} M', 'label': 'triangles in the web model'},
        {'value': '9 of 9' if ok else 'see log', 'label': 'handlebar positions clear, lock to lock'},
        {'value': '14', 'label': 'forked spokes in two wheels'},
        {'value': str(sum(1 for o in bpy.data.collections['Honda Hness CB350'].all_objects if o.type == 'MESH')), 'label': 'named parts'},
    ],
}
Path('viewer/stats.json').write_text(json.dumps(stats, indent=1))
print(json.dumps(stats))
