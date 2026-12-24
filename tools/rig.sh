#!/bin/sh
# tools/rig.sh ID [SOURCE.blend] [OUTDIR]
# Rigs one vehicle from start to finish: moving parts, lamps, clips, web, light and collision files, FBX and Blender.
# BLENDER is the program to use. The results land in out/rig; tools/rig-publish.py then puts them on the site.
set -eu
here=$(cd "$(dirname "$0")" && pwd)
id=$1
source=${2:-$here/../../$id/out/build/$id.blend}
out=${3:-$here/../out/rig}
mkdir -p "$out"
"${BLENDER:-blender}" -b --python-exit-code 1 --python "$here/rig.py" -- "$id" "$source" "$out" > "$out/$id.log" 2>&1 || { tail -20 "$out/$id.log"; exit 1; }
grep -E '^(WARN|RIG)' "$out/$id.log" || true
node "$here/rig-pack.mjs" "$id" "$out"
