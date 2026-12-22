#!/bin/sh
# Quick iteration: coarse voxels, no decimation, small low-sample renders.
B=${BLENDERCLI:-/home/user/blendercli-bin/BlenderCLI-v0.4.0-linux-x64/blender}
[ "$1" = - ] || sh model/parts.sh out/draft "${1:-.008}" > out/draft-mesh.log
$B model/build.py out/draft out/draft-build > out/draft-build.log 2>&1
grep -E "CLEARANCE|TRIANGLES|Error|line " out/draft-build.log | cut -c1-2500
echo "${VIEWS:-front-left,side,rear-right}" | tr ',' '\n' | xargs -P 3 -I{} sh -c "RENDER_OUT=out/draft-render RENDER_VIEWS={} RENDER_SIZE=1000 RENDER_SPP=16 $B open out/draft-build/omni.blend run model/render.py 2>&1 | grep rendered"
