#!/bin/sh
# Polygonise all parts at voxel size $2 into $1, four at a time.
set -e
printf '%s\n' body lids glass,lamps,bumpers FL,FR RL,RR anchors | xargs -P 4 -I{} nice -n 5 python3 "$(dirname "$0")/mesh.py" "$1" "$2" {}
