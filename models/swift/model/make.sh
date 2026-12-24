#!/bin/sh
# Full build: 5 mm field, BlenderCLI assembly and checks, Cycles renders, web assets.
set -e
cd "$(dirname "$0")/.."
B=${BLENDERCLI:-/home/user/blendercli-bin/BlenderCLI-v0.4.0-linux-x64/blender}
sh model/parts.sh out/parts .005
python3 model/seals.py out/parts
nice -n 10 $B model/build.py out/parts out/build .06 > out/build.log 2>&1
grep -E "TRIANGLES|CLEARANCE" out/build.log
RENDER_OUT=out/renders RENDER_VIEWS=${VIEWS:-front-left,rear-right} RENDER_SIZE=${SIZE:-1600} RENDER_SPP=${SPP:-64} \
  nice -n 10 $B open out/build/swift.blend run model/render.py 2>&1 | grep rendered
$B open out/build/swift.blend run model/measure.py 2>&1 | grep '^{"dim'
node tools/pack.mjs out/build/swift.glb viewer/swift.glb
cp out/parts/ground.png viewer/
python3 -c "
import imageio.v3 as iio
for n in ['front-left', 'rear-right']:
    iio.imwrite(f'viewer/{n}.jpg', iio.imread(f'out/renders/{n}.png')[..., :3], quality=86)
"
