#!/bin/sh
# Quick iteration: coarse voxels, no decimation, small low-sample renders.
B=${BLENDERCLI:-/home/user/blendercli-bin/BlenderCLI-v0.4.0-linux-x64/blender}
[ "$1" = - ] || python3 model/mesh.py out/draft "${1:-.004}" > out/draft-mesh.log
$B model/build.py out/draft out/draft-build > out/draft-build.log 2>&1
grep -E "CLEARANCE|TRIANGLES|Error|line " out/draft-build.log | cut -c1-2500
echo "${VIEWS:-side,front-left,side-left}" | tr ',' '\n' | xargs -P 3 -I{} sh -c "RENDER_OUT=out/draft-render RENDER_VIEWS={} RENDER_SIZE=1000 RENDER_SPP=16 $B open out/draft-build/classic.blend run model/render.py 2>&1 | grep rendered"
