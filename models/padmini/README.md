# Premier Padmini · BlenderCLI study

A Premier Padmini (the Indian-built Fiat 1100 D) in Bombay kaali-peeli taxi colours. It uses the same pipeline as the Ambassador next door and appears as the second tab of that viewer.

## Pipeline

1. `model/field.py`: the body as a signed-distance field in NumPy. It covers the plan, centre and wing-top profiles, the slab sides with a crease at 0.80 m, the headlamp nacelles, the tail-lamp fins, a wrap-round glasshouse, the arches, and the door and window outlines.
2. `model/mesh.py`: marching cubes at 5 mm. Triangles are cut exactly along every material border. It also writes:
   - per-vertex field normals;
   - anchor points for the trim: the side strip, louvres, gutters, lamps and plates;
   - the plan-view bumper path;
   - the `ground.png` contact shadow.
3. `model/build.py` (BlenderCLI): assembles the car.
   - Doors on hinges, turned wheels and lamps.
   - Swept chrome trim: bumpers, grille, side strip, sill mouldings and gutters.
   - The cabin interior.
   - A door and wheel clearance sweep with `bl_shape`.
   - Exports `padmini.glb`.
4. `model/render.py` and `model/measure.py`: Cycles stills, and `viewer/stats.json` against the published figures.
5. `tools/pack.mjs`: 16-bit quantised GLB for the web.

Run `sh model/make.sh` for the full build, or `sh model/draft.sh .01` for a quick coarse one.

## Measurements

The published figures are 3.93 m long, 1.46 m wide, 1.47 m tall, with a 2.34 m wheelbase, 1.23 m track and 5.20-14 tyres. No straight side-on photograph was available, so the side view was measured three ways:

- **Rectification.** Angled photos were warped onto the side plane with a homography taken from the two wheels: hub, tyre top and tyre foot, against the known wheelbase and tyre radius. This gave the belt (1.0 m), roof (1.45 m), crease and strip (0.80 m), door shut lines (+0.66, −0.29, −1.0 m), arches (radius 0.37 m) and sill height.
- **Cross-ratios.** The overhangs were checked along the chrome strip, with the two hubs and the strip's vanishing point as the reference. They come out at 0.68 m front and 0.91 m rear, to the bumpers. The photo whose tail was hidden behind a scooter was set aside.
- **Camera overlay.** A camera was solved for a three-quarter photo of a Bombay taxi, and the model's outline and feature lines were overlaid on it.

Detail placement (the reversing lamp under each tail lamp, the plate at tail-lamp height, the fuel flap on the left rear wing) follows the reference photographs. The plate lettering is made up, and there are no badges.

## Proportion check by camera fits

Side rectification is only trustworthy between the wheels, so the overhangs were
checked by solving a camera for each of five photos (`solve2.py`-style least
squares): control points are the wheel hubs and rims (known size), the door
handles, chrome strip and fuel flap (already measured on the side plane), with
the tail lamps or headlamps solved as an unknown symmetric pair. Three rear
three-quarter photos put the tail lamp lenses at x = -1.957, -2.002 and -1.950
(z = 0.80), against -2.06 in the first model: the rear overhang behind the arch
is now squeezed by `field.REAR_K` (design x -> actual x), giving 3.93 m over the
overriders. The front lamps stay at x = 1.80, z = 0.79.
