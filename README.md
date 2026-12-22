# Indian classics in 3D

A 3D showroom of famous Indian cars, modelled in code with [BlenderCLI](https://github.com/SamG-Coder/BlenderCLI) and shaped from photographs.

**Open it: https://rogueminddev-eng.github.io/indian-classics/**

| Car | Model length | Real length |
| --- | ---: | ---: |
| Hindustan Ambassador | 4.34 m | 4.325 m |
| Premier Padmini | 3.94 m | 3.93 m |
| Maruti 800 (1986 to late 1990s shape) | 3.35 m | 3.335 m |
| Tata Nano (2008 to 2014 body) | 3.10 m | 3.099 m |

Walk around each car, change its paint, open the doors, switch on the lamps and download it. More cars and bikes are being added.

## Downloads

Press **Download** on the site for GLB, FBX, Blender, OBJ or STL. The FBX and Blender files are also in [`site/files`](site/files), and the web models are `site/*.glb`. The Blender files were saved by Blender 5.4; use GLB in older versions. The STL is made of many shells and needs repair before 3D printing.

## What is where

- `site/`: the website, published by GitHub Pages. No build step. `vehicles.js` lists the cars.
- `models/<car>/model/`: the Python code that shapes, assembles, checks, renders and measures each car.
- `tools/`: browser checks and garage pictures.

Run it locally with `python3 -m http.server -d site`. Test it with `npm install && npm test`.

To rebuild a car you need Python 3 with `numpy scipy scikit-image imageio`, Node 22+ and BlenderCLI: `cd models/nano && BLENDERCLI=/path/to/blender sh model/make.sh`. Results go to that car's `viewer/` folder.

## Limits

These are unofficial study models, not connected with the carmakers; names and badges belong to their owners. Curves come from photographs on Wikimedia Commons, not factory drawings. Cabins, undersides and panel depths are partly inferred.

The site includes three.js (MIT, see `site/three/LICENSE.txt`).
