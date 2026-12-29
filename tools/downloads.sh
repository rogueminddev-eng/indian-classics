#!/bin/sh
# tools/downloads.sh [MESSAGE]: send the ZIP files in out/files to the downloads branch, which the website fetches them from.
# The branch is rebuilt as one commit each time, so old versions of these large files do not pile up.
set -eu
here=$(cd "$(dirname "$0")/.." && pwd)
work=$here/out/downloads
remote=$(git -C "$here" remote get-url origin)
[ -d "$work/.git" ] || git init -q -b downloads "$work"
cd "$work"
# ZIPs are compressed already, so git should not try again.
git config core.bigFileThreshold 1m; git config core.compression 0
git remote remove origin 2>/dev/null || true
git remote add origin "$remote"
rm -f ./*.zip
cp "$here"/out/files/*.zip .
cat > README.md <<'T'
# Downloads

FBX, Blender and light game versions of every vehicle on https://rogueminddev-eng.github.io/indian-classics/

Each ZIP holds a guide, `USING.txt`. The source is on the `main` branch.
T
git add -A
if git rev-parse -q --verify HEAD > /dev/null; then git commit -q --amend -m "${1:-Vehicle downloads}"; else git commit -q -m "${1:-Vehicle downloads}"; fi
git push --force origin downloads
