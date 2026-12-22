#!/bin/sh
# Full build: fine field, BlenderCLI assembly and checks, Cycles renders, web assets.
set -e
cd "$(dirname "$0")/.."
B=${BLENDERCLI:-/home/user/blendercli-bin/BlenderCLI-v0.4.0-linux-x64/blender}
[ "$1" = assemble ] || python3 model/mesh.py out/parts .0025
$B model/build.py out/parts out/build .17 > out/build.log 2>&1
grep -E "TRIANGLES|CLEARANCE" out/build.log
echo "${VIEWS:-front-left,rear-right}" | tr ',' '\n' | xargs -P 2 -I{} sh -c "RENDER_OUT=out/renders RENDER_VIEWS={} RENDER_SIZE=${SIZE:-1600} RENDER_SPP=${SPP:-64} $B open out/build/himalayan.blend run model/render.py 2>&1 | grep rendered"
$B open out/build/himalayan.blend run model/measure.py 2>&1 | grep '^{"dim'
[ -d node_modules ] || ln -s ../nano/node_modules node_modules
node tools/pack.mjs out/build/himalayan.glb viewer/himalayan.glb
cp out/parts/ground.png viewer/
python3 -c "
import imageio.v3 as iio
for n in ['front-left', 'rear-right']:
    iio.imwrite(f'viewer/{n}.jpg', iio.imread(f'out/renders/{n}.png')[..., :3], quality=86)
"
