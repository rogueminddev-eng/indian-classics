"""Cycles studio renders of the assembled car.

blender open out/build/scorpion.blend run model/render.py   (with RENDER_* env vars)

RENDER_OUT   output folder           (default out/renders)
RENDER_VIEWS comma list of views     (default front-left,rear-right)
RENDER_SIZE  long edge in pixels     (default 1600)
RENDER_SPP   Cycles samples          (default 96)
RENDER_DOORS door angle in degrees   (default 0)
"""
import os
from math import radians
from pathlib import Path

import bpy
from mathutils import Vector

out = Path(os.environ.get('RENDER_OUT', 'out/renders'))
out.mkdir(parents=True, exist_ok=True)
views = os.environ.get('RENDER_VIEWS', 'front-left,rear-right').split(',')
size = int(os.environ.get('RENDER_SIZE', 1600))
spp = int(os.environ.get('RENDER_SPP', 96))
doors = float(os.environ.get('RENDER_DOORS', 0))

scene = bpy.context.scene
for name in ('Door FL', 'Door FR', 'Door RL', 'Door RR'):
    hinge = bpy.data.objects.get(name + ' hinge')
    if hinge:
        hinge.rotation_euler.z = radians(-doors if name.endswith('L') else doors)

# Studio: a pale cyclorama floor, broad soft key, rim and fill lights.
if 'Studio floor' not in bpy.data.objects:
    bpy.ops.mesh.primitive_plane_add(size=40, location=(0, 0, 0))
    floor = bpy.context.object
    floor.name = 'Studio floor'
    m = bpy.data.materials.new('Studio floor')
    p = m.node_tree.nodes['Principled BSDF']
    p.inputs['Base Color'].default_value = (.15, .145, .14, 1)
    p.inputs['Roughness'].default_value = .6
    floor.data.materials.append(m)
    for name, loc, rot, power, sz in (
            ('Key', (1.5, 3.5, 5.5), (radians(-35), radians(8), 0), 2100, 4.5),
            ('Top', (0, 0, 6), (0, 0, 0), 1400, 6),
            ('Rim', (-5, -3, 3), (radians(60), 0, radians(-120)), 900, 3),
            ('Fill', (5, -4, 2.5), (radians(70), 0, radians(50)), 450, 4)):
        light = bpy.data.lights.new(name, 'AREA')
        light.energy, light.size = power, sz
        ob = bpy.data.objects.new(name, light)
        ob.location, ob.rotation_euler = loc, rot
        scene.collection.objects.link(ob)
    world = scene.world or bpy.data.worlds.new('World')
    scene.world = world
    bg = world.node_tree.nodes['Background']
    bg.inputs['Color'].default_value = (.75, .75, .72, 1)
    bg.inputs['Strength'].default_value = .42

cam_data = bpy.data.cameras.get('Studio camera') or bpy.data.cameras.new('Studio camera')
cam = bpy.data.objects.get('Studio camera') or bpy.data.objects.new('Studio camera', cam_data)
if cam.name not in scene.collection.objects:
    scene.collection.objects.link(cam)
scene.camera = cam
cam_data.lens = 70

VIEWS = {
    'front-left': ((6.5, 4.0, 1.75), (0.0, 0, .76)),
    'rear-right': ((-6.3, -4.3, 1.85), (-0.1, 0, .76)),
    'side': ((0, 8.6, 1.0), (0, 0, .72)),
    'side-left': ((0, 8.6, 1.0), (0, 0, .72)),
    'front': ((8.6, 0, .95), (0, 0, .72)),
    'rear': ((-8.6, 0, 1.1), (0, 0, .72)),
    'top': ((0, 0, 11), (0, 0, 0)),
    'interior': ((-.55, .12, 1.22), (.75, -.20, .88)),
    'front-close': ((4.6, 2.6, 1.4), (1.1, 0.1, .62)),
    'rear-close': ((-4.4, -2.4, 1.3), (-1.1, 0, .65)),
    'a-pillar': ((2.9, 2.7, 1.5), (.4, .5, 1.1)),
    'pillars-side': ((-.2, 4.8, 1.2), (-.2, 0, 1.1)),
    'pillars-front': ((4.6, 0, 1.3), (0, 0, 1.1)),
    'pillars-rear': ((-4.6, 0, 1.4), (-.6, 0, 1.08)),
    'c-pillar': ((-.6, 2.7, 1.6), (-1.2, .55, 1.05)),
    'lamp-close': ((3.4, 1.7, 1.0), (1.75, .62, .68)),
    'tail-close': ((-3.4, -1.7, 1.1), (-1.65, -.62, .82)),
}

scene.render.engine = 'CYCLES'
scene.cycles.samples = spp
scene.cycles.use_denoising = True
scene.render.resolution_x = size
scene.render.resolution_y = size // 2
scene.render.resolution_percentage = 100
scene.render.film_transparent = False
scene.view_settings.view_transform = 'AgX'
scene.view_settings.look = 'AgX - Medium High Contrast'
scene.view_settings.exposure = -.75

for view in views:
    eye, target = VIEWS[view]
    cam.location = eye
    d = Vector(target) - Vector(eye)
    cam.rotation_euler = d.to_track_quat('-Z', 'Y').to_euler()
    if view == 'top':
        cam.rotation_euler = (0, 0, radians(-90))
    scene.render.filepath = str(out / f'{view}.png')
    bpy.ops.render.render(write_still=True)
    print('rendered', scene.render.filepath)
