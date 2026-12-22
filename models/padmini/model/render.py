"""Cycles studio renders of the assembled car.

blender open out/padmini.blend run model/render.py   (with RENDER_* env vars)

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
    'front-left': ((6.8, 4.2, 1.7), (-0.05, 0, .7)),
    'rear-right': ((-6.6, -4.5, 1.8), (-0.15, 0, .7)),
    'side': ((0, 9.5, 1.1), (0, 0, .78)),
    'front': ((9.5, 0, 1.0), (0, 0, .8)),
    'rear': ((-9.5, 0, 1.2), (0, 0, .8)),
    'top': ((0, 0, 12), (0, 0, 0)),
    'interior': ((2.2, 2.6, 2.2), (.1, 0, .85)),
    'front-right-low': ((6.2, -6.9, 1.25), (0.15, 0, .72)),
    'front-close': ((5.6, 3.4, 1.9), (0.6, 0.1, .62)),
    'r08': ((4.6, 3.3, 2.05), (1.2, 0.25, .62)),
    'r11': ((-4.2, -2.2, .78), (-1.6, -.05, .72)),
    'c-pillar': ((-.2, 2.9, 1.75), (-1.25, .6, 1.05)),
    'lamp-close': ((3.3, 1.5, .95), (1.85, .55, .78)),
    'r08far': ((7.2, 5.0, 2.3), (0.4, 0.1, .6)),
    'rear-close': ((-5.4, -2.6, 1.25), (-0.9, 0, .7)),
    'side-left': ((0.1, 11, .95), (0.1, 0, .78)),
    'p22': ((-5.2, 4.3, 1.45), (-0.7, 0.1, .62)),
    'p30': ((7.6, 0, 2.55), (0.5, 0, .8)),
    'a-pillar': ((3.2, 3.0, 1.55), (.45, .55, 1.12)),
    'pillars-side': ((-.2, 5.2, 1.25), (-.2, 0, 1.12)),
    'pillars-front': ((5.0, 0, 1.35), (0, 0, 1.15)),
    'pillars-rear': ((-5.0, 0, 1.45), (-.6, 0, 1.12)),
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

ORTHO = {   # true orthographic views, 2 px per cm at RENDER_SIZE 1000 (5 m wide frame)
    'ortho-side': ((0, 12, .75), (0, 0, .75)),
    'ortho-front': ((12, 0, .75), (0, 0, .75)),
    'ortho-rear': ((-12, 0, .75), (0, 0, .75)),
}
VIEWS.update(ORTHO)
for view in views:
    eye, target = VIEWS[view]
    cam_data.type = 'ORTHO' if view in ORTHO else 'PERSP'
    cam_data.ortho_scale = 5.0
    cam.location = eye
    d = Vector(target) - Vector(eye)
    cam.rotation_euler = d.to_track_quat('-Z', 'Y').to_euler()
    if view == 'top':
        cam.rotation_euler = (0, 0, radians(-90))
    scene.render.filepath = str(out / f'{view}.png')
    bpy.ops.render.render(write_still=True)
    print('rendered', scene.render.filepath)
