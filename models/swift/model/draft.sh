#!/bin/sh
# Quick iteration: coarse voxels, no decimation, small low-sample renders.
set -e
B=${BLENDERCLI:-/home/user/blendercli-bin/BlenderCLI-v0.4.0-linux-x64/blender}
VOX=${1:-.012}
sh model/parts.sh out/draft "$VOX" > out/draft-mesh.log
nice -n 10 $B model/build.py out/draft out/draft-build > out/draft-build.log 2>&1
grep -E "CLEARANCE|TRIANGLES" out/draft-build.log | cut -c1-3000
RENDER_OUT=out/draft-render RENDER_VIEWS=${VIEWS:-front-left,side,rear-right} RENDER_SIZE=900 RENDER_SPP=16 \
  nice -n 10 $B open out/draft-build/swift.blend run model/render.py 2>&1 | grep rendered
