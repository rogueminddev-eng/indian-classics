# Ambassador · BlenderCLI study

An interactive 3D model of a Hindustan Ambassador-style saloon, India's classic car (1958–2014), built with [BlenderCLI](https://github.com/SamG-Coder/BlenderCLI) the same way as the [Fastback GT](https://github.com/SamG-Coder/Fastback-GT) study.

Open `viewer/index.html` from a web server to orbit the car, change the paint (ivory, Kolkata taxi yellow, black, maroon, pastel blue), open all four doors and switch views. **Build notes** compares two Cycles renders with the real car's published dimensions.

This is an unofficial learning study. It carries no badges or trademarks.

## How it was made

1. **Shape** – `model/field.py` describes the body as one signed-distance field in NumPy. It covers the high domed bonnet with its wing valleys and a beak over the broad arched grille, the headlamp nacelles, the arched roof over a tall glasshouse with front vent windows, the boot falling from the rear window, wheel arches with inner wheelhouses, and the window and door cuts. The proportions come from the published figures: 4.325 m long, 1.662 m wide, 1.593 m tall, with a 2.464 m wheelbase and 1.36 m track. Curves were matched to photographs on Wikimedia Commons. The nose and tail lengths were measured off a side-on photo and a three-quarter view, so the lower body is drawn in a "design" x that is squeezed ahead of the windscreen and stretched behind the rear doors. The front (bonnet height, grille arch, headlamp set-back, bumper height) was then checked against a museum photo from a fitted camera.
2. **Polygonise** – `model/mesh.py` runs marching cubes at 5 mm. It outputs the body shell, four doors with 8 mm shut lines, glass sheets, plus the bumpers' plan line for BlenderCLI to sweep the chrome bars along. Each vertex is classified as paint, trim, chrome, rubber or black from the field itself. The script also writes surface anchors for the trim and a contact shadow.
   For a smooth finish, `mesh.py` also cuts the triangles exactly along every material border (seams, rubbers, trim), and stores the field's gradient as each vertex's normal. `build.py` keeps those normals through decimation, so the paint shades as one continuous surface.
3. **Assemble and check** – `model/build.py` runs inside BlenderCLI. It loads the panels and adds the turned wheels, hub caps, chrome-bucket headlamps, pill-shaped tail lamps on the rear-wing fins, wing mirrors, an egg-crate grille, ribbed overriders, chrome sill mouldings, rain gutters, treaded tyres, lettered number plates, handles, wipers and a right-hand-drive bench-seat cabin. It places the hinge and axle pivots and decimates for the web while keeping trim edges at full resolution. It then runs `bl_shape.sweep`:

   | Check | Result |
   | --- | --- |
   | Four doors, 0–65° in 5° steps | 56 of 56 positions clear (1.5 mm minimum) |
   | Front and rear wheels, full turn in 30° steps | 24 of 24 positions clear (5 mm minimum) |

4. **Render and measure** – `model/render.py` makes the Cycles studio renders. `model/measure.py` writes `viewer/stats.json`.
5. **Pack** – `tools/pack.mjs` welds and quantizes the GLB. It needs no WebAssembly decoder, and it asserts that every pivot, material and triangle survives.

| Dimension | Model | Published |
| --- | ---: | ---: |
| Length | 4.336 m | 4.325 m |
| Width (body) | 1.668 m | 1.662 m |
| Height | 1.593 m | 1.593 m |
| Wheelbase | 2.464 m | 2.464 m |
| Track | 1.360 m | 1.360 m |

## Rebuild

You need Python 3 with `numpy scipy scikit-image imageio`, Node 22+, and the BlenderCLI release for your platform.

~~~sh
npm install
BLENDERCLI=/path/to/BlenderCLI/blender model/make.sh   # about 8 minutes on 4 CPU cores
node tools/check.cjs                                   # drives the viewer in Chromium
~~~

For quick shape iteration, `model/draft.sh .012` builds coarse panels with no decimation and renders small previews.

## Viewer notes

The viewer includes the fixes from the Fastback GT review:
- A lost WebGL context is restored instead of switching to the still image.
- The render resolution never drops below one device pixel.
- Selecting text in the notes never closes the dialog.
- A tap on the canvas keeps the selected view.
- Fullscreen errors are caught.
- Loading progress is announced in steps instead of on every byte.

three.js 0.187.0 loads from jsDelivr through an import map.

## Limits

- Panel depths, the cabin and the underbody are inferred.
- The ground shadow comes from the closed car, so it does not move when the doors open.
- Glass is a single sheet.
- The front wheels do not steer.
