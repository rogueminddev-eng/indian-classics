"""rig-publish.py ID [OUTDIR]: put a rigged vehicle on the site. Replaces its web model and its three download archives."""
import json
import re
import shutil
import sys
import zipfile
from pathlib import Path

root = Path(__file__).resolve().parent.parent
vid = sys.argv[1]
out = Path(sys.argv[2]) if len(sys.argv) > 2 else root / 'out/rig'
site = root / 'site'
files_dir = root / 'out/files'                 # tools/downloads.sh sends these to the downloads branch
files_dir.mkdir(parents=True, exist_ok=True)
entry = re.search(rf"^  {vid}: \{{.*?full: '([^']+)'", (site / 'vehicles.js').read_text(), re.S | re.M)
label = entry[1].replace('’', '').replace(' ', '-')
old = files_dir / f'{vid}-fbx.zip'
if old.exists():                                # keep the name people already have
    label = next(Path(n).stem for n in zipfile.ZipFile(old).namelist() if n.endswith('.fbx'))
facts = json.loads((out / f'{vid}-rig.json').read_text())['facts']
text = f"""{label.replace('-', ' ')}

Lamps in this vehicle, each with a hidden lit part called Lamp_<name>_On:
{chr(10).join(f'  {n}: {i["function"].replace("_", " ")}, {i["technology"]}' for n, i in facts['lamps'].items())}

Clips:
{chr(10).join(f'  {n}: {i["seconds"]:.2f} s{", loop" if i["loop"] else ""}' for n, i in facts['clips'].items())}

""" + (root / 'docs/USING.md').read_text()
for f in [*out.glob(f'{vid}*.glb'), out / f'{vid}.fbx']:
    leak = re.search(rb'/(?:home|tmp|root|Users)/[ -~]+', f.read_bytes())
    assert not leak, f'{f.name} names a folder on this computer: {leak[0][:80]}'
shutil.copy(out / f'{vid}.glb', site / f'{vid}.glb')
for kind, files in {'fbx': [('.fbx', '.fbx')], 'blend': [('.blend', '.blend')], 'light': [('-light.glb', '-light.glb'), ('-collision.glb', '-collision.glb')]}.items():
    with zipfile.ZipFile(files_dir / f'{vid}-{kind}.zip', 'w', zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for src, name in files:
            z.write(out / f'{vid}{src}', label + name)
        z.writestr('USING.txt', text)
print(vid, *(f'{f.name} {f.stat().st_size}' for f in [site / f'{vid}.glb', *sorted(files_dir.glob(f'{vid}-*.zip'))]))
