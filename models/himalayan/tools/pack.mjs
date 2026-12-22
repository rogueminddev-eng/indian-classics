// Shrink the BlenderCLI export for the web viewer, keeping every pivot and material.
// Quantization needs no decoder, so the page loads without WebAssembly.
import {NodeIO} from '@gltf-transform/core'
import {ALL_EXTENSIONS} from '@gltf-transform/extensions'
import {dedup, prune, weld, quantize} from '@gltf-transform/functions'
import assert from 'node:assert/strict'
import {stat} from 'node:fs/promises'

const src = process.argv[2] ?? 'out/build/himalayan.glb'
const dest = process.argv[3] ?? 'viewer/himalayan.glb'
const io = new NodeIO().registerExtensions(ALL_EXTENSIONS)
const doc = await io.read(src)

const summary = d => {
  const root = d.getRoot()
  const prims = root.listNodes().flatMap(n => n.getMesh()?.listPrimitives() ?? [])
  return {
    pivots: root.listNodes().filter(n => /^Steering pivot$|^Axle [FR]$/.test(n.getName())).map(n => n.getName()).sort(),
    triangles: prims.reduce((n, p) => n + (p.getIndices()?.getCount() ?? 0) / 3, 0),
    materials: root.listMaterials().length,
  }
}
const before = summary(doc)
await doc.transform(
  dedup(), prune(), weld(),
  quantize({quantizePosition: 16, quantizeNormal: 16, quantizeTexcoord: 12}),
)
await io.write(dest, doc)
const after = summary(await io.read(dest))
assert.deepEqual(after.pivots, before.pivots)
assert.equal(after.triangles, before.triangles)
assert.equal(after.materials, before.materials)
assert.equal(after.pivots.length, 3)
console.log({...after, megabytes: +((await stat(dest)).size / 2 ** 20).toFixed(2)})
