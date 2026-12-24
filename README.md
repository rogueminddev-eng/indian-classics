# Indian Vehicles in 3D

A 3D showroom of famous Indian cars and motorcycles, modelled in code with [BlenderCLI](https://github.com/SamG-Coder/BlenderCLI) and shaped from photographs.

**Open it: https://rogueminddev-eng.github.io/indian-classics/**

| Vehicle | Model length | Real length |
| --- | ---: | ---: |
| Hindustan Ambassador | 4.34 m | 4.325 m |
| Premier Padmini | 3.94 m | 3.93 m |
| Maruti 800 (1986 to late 1990s shape) | 3.35 m | 3.335 m |
| Tata Nano (2008 to 2014 body) | 3.10 m | 3.099 m |
| Maruti Omni (1998 onwards nose) | 3.35 m | 3.37 m |
| Royal Enfield Bullet 350 (cast-iron engine) | 2.08 m | 2.12 m |
| Royal Enfield Classic 350 (twin-disc, single seat) | 2.15 m | 2.16 m |
| Royal Enfield Himalayan 450 (spoked wheels) | 2.245 m | 2.245 m |
| Royal Enfield Hunter 350 (cast wheels) | 2.06 m | 2.055 m |
| Harley-Davidson X440 (cast wheels) | 2.16 m | 2.168 m |
| Honda H’ness CB350 | 2.16 m | 2.163 m |
| Triumph Scrambler 400 X | 2.13 m | not on the maker’s page; its 1.417 m wheelbase matches |
| Yezdi Adventure | 2.17 m | not stated by the maker; its 1.465 m wheelbase matches |
| TVS Ronin | 2.06 m | 2.040 m |

Walk around each one, change its paint, open the doors or steer the bike, switch on the headlamps, indicators and brake lights, and download it. More cars and bikes are being added.

## Downloads

Press **Download** on the site for GLB, FBX, Blender, OBJ, STL or the light **Game** version. In all but OBJ and STL the lamps can be switched on, the parts move and there are ready animation clips. [How to use them](docs/USING.md) lists every name, with examples for three.js, Blender, Godot, Unity and Unreal. The FBX, Blender and Game files are also in [`site/files`](site/files), and the web models are `site/*.glb`. The Blender files were saved by Blender 5.4; use GLB in older versions. The STL is made of many shells and needs repair before 3D printing.

## What is where

- `site/`: the website, published by GitHub Pages. No build step. `vehicles.js` lists every vehicle.
- `models/<vehicle>/model/`: the Python code that shapes, assembles, checks, renders and measures each one.
- `tools/`: browser checks, garage pictures and the rigging step below.
- `docs/USING.md`: how to use the lamps, moving parts and clips.

Run it locally with `python3 -m http.server -d site`. Test it with `npm install && npm test`.

To rebuild a vehicle you need Python 3 with `numpy scipy scikit-image imageio`, Node 22+ and BlenderCLI: `cd models/nano && BLENDERCLI=/path/to/blender sh model/make.sh`. Results go to its `viewer/` folder.

## Lamps, moving parts and clips

The models are built without lamps or clips. One step adds them to any finished vehicle and never changes its shape. After rebuilding a vehicle, run:

```sh
npm install
BLENDER=/path/to/blender tools/rig.sh nano path/to/nano.blend
python3 tools/rig-publish.py nano
```

The first command writes the rigged `.blend`, `.fbx`, web, light and collision files and a report to `out/rig/`. The second puts them on the site. It takes one to three minutes.

What each vehicle has, such as which part is which lamp and whether it is a bulb or LEDs, is in `tools/rig_vehicles.py`. Notes there say what is known and what was inferred. Everything else is measured. Before a part is allowed to move it is swept through its travel, and it stays fixed if it would touch another part; `out/rig/<id>-rig.json` lists every result.

What does not move: bonnets, boots and tailgates are part of one body shell; bike suspension and some side stands, pedals and levers would touch other parts or stretch a spring; the chain does not run with the wheel. Car front wheels only steer 10° to 18°, because the inner wheel arches are close to the tyres.

## Limits

These are unofficial study models, not connected with the makers; names and badges belong to their owners. Curves come from photographs on Wikimedia Commons and, for the Classic 350, Himalayan 450, Hunter 350, Harley-Davidson X440, Honda H’ness CB350, Triumph Scrambler 400 X, Yezdi Adventure and TVS Ronin, the makers’ public pictures, brochures and manuals, not factory drawings. Cabins, undersides and panel depths are partly inferred.

The site includes three.js (MIT, see `site/three/LICENSE.txt`).
