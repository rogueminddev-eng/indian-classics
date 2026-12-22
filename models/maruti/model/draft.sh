#!/bin/sh
# Quick iteration: coarse voxels, no decimation, small low-sample renders.
set -e
B=${BLENDERCLI:-blender}
VOX=${1:-.012}
nice -n 10 python3 model/mesh.py out/draft "$VOX" > out/draft-mesh.log
nice -n 10 $B model/build.py out/draft out/draft-build > out/draft-build.log 2>&1
grep -E "CLEARANCE|TRIANGLES" out/draft-build.log | cut -c1-3000
RENDER_OUT=out/draft-render RENDER_VIEWS=${VIEWS:-front-left,side,rear-right} RENDER_SIZE=900 RENDER_SPP=16 \
  nice -n 10 $B open out/draft-build/maruti.blend run model/render.py 2>&1 | grep rendered
