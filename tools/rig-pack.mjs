// node tools/rig-pack.mjs ID DIR
// Turns DIR/ID-raw.glb from rig.py into DIR/ID.glb (full detail, for web pages), DIR/ID-light.glb (fewer triangles and
// parts, for games) and DIR/ID-collision.glb, then checks that every pivot, lamp, light and clip is still there.
import {Logger, NodeIO, PropertyType} from '@gltf-transform/core'
import {ALL_EXTENSIONS} from '@gltf-transform/extensions'
import {compactPrimitive, dedup, joinPrimitives, prune, quantize, resample, weld} from '@gltf-transform/functions'
import {MeshoptSimplifier} from 'meshoptimizer'
import assert from 'node:assert/strict'
import {readFile, stat, writeFile} from 'node:fs/promises'

const [id, dir] = process.argv.slice(2)
const io = new NodeIO().registerExtensions(ALL_EXTENSIONS)
const rig = JSON.parse(await readFile(`${dir}/${id}-rig.json`, 'utf8'))
const LIGHT_TRIANGLES = 130000
const tris = doc => doc.getRoot().listNodes().flatMap(n => n.getMesh()?.listPrimitives() ?? []).reduce((n, p) => n + (p.getIndices()?.getCount() ?? 0) / 3, 0)
const isLit = n => /^Lamp_.*_On$/.test(n.getName())

// What Blender cannot write: facts as real data, lights that are off, switches that snap.
const finish = doc => {
  const root = doc.getRoot()
  Object.assign(root.getAsset(), {generator: 'Indian Vehicles rig'})
  for (const n of root.listNodes()) {
    const x = {...n.getExtras()}
    if (typeof x.vehicle === 'string') x.vehicle = JSON.parse(x.vehicle)
    n.setExtras(x)
    if (isLit(n)) n.setScale([0, 0, 0])
    const l = n.getExtension('KHR_lights_punctual')
    if (l) l.setIntensity(0)
  }
  // Blender leaves out channels that hold one value, so the lamp switches and the parked pose are written here.
  const byName = new Map(root.listNodes().map(n => [n.getName(), n]))
  const old = new Map(root.listAnimations().map(a => [a.getName(), a]))
  const facts = byName.get('Vehicle').getExtras().vehicle
  const buffer = root.listBuffers()[0]
  const track = (clip, node, path, times, values) => {
    const accessor = (type, a) => doc.createAccessor().setType(type).setArray(new Float32Array(a)).setBuffer(buffer)
    const sampler = doc.createAnimationSampler().setInterpolation('STEP').setInput(accessor('SCALAR', times)).setOutput(accessor(path === 'rotation' ? 'VEC4' : 'VEC3', values.flat()))
    clip.addSampler(sampler).addChannel(doc.createAnimationChannel().setTargetNode(node).setTargetPath(path).setSampler(sampler))
  }
  const movers = new Map()
  for (const a of old.values()) for (const c of a.listChannels()) movers.set(c.getTargetNode().getName() + c.getTargetPath(), c)
  for (const name of Object.keys(facts.clips)) {
    const clip = doc.createAnimation(name)
    if (name === 'Rest') {
      for (const c of movers.values()) {
        const n = c.getTargetNode(), path = c.getTargetPath()
        if (!isLit(n)) { const v = {rotation: n.getRotation(), translation: n.getTranslation(), scale: n.getScale()}[path]; track(clip, n, path, [0, 1 / 30], [v, v]) }
      }
      for (const n of root.listNodes()) if (isLit(n)) track(clip, n, 'scale', [0, 1 / 30], [[0, 0, 0], [0, 0, 0]])
    } else if (rig.switches[name]) {
      for (const [n, keys] of Object.entries(rig.switches[name])) track(clip, byName.get(n), 'scale', keys.map(k => k[0] / 30), keys.map(k => [k[1], k[1], k[1]]))
    } else {
      assert(old.get(name), `${name} was not exported`)
      for (const c of old.get(name).listChannels()) clip.addSampler(c.getSampler()).addChannel(c)
    }
    assert(clip.listChannels().length, name)
  }
  for (const a of old.values()) a.dispose()
}

const summary = doc => {
  const root = doc.getRoot(), names = root.listNodes().map(n => n.getName()).filter(Boolean)
  return {
    pivots: names.filter(n => /_pivot_node$|^Steering(_wheel)?_pivot$|_(lever|pedal)_pivot$|^Axle_[FR][LR]?$|^Door_.._hinge$|^Steer_F.$|^Suspension_..?$|_stretch$|^Shock(_[LR])?(_lower|_spring)?$|^Chain_(upper|lower|front|rear)$|^(Bonnet|Boot|Tailgate|Hatch)_hinge$|^(Mount|Light)_|^Lamp_.*_On$|^Vehicle$/.test(n)).sort(),
    clips: root.listAnimations().map(a => `${a.getName()} ${a.listChannels().length}`).sort(),
    materials: root.listMaterials().map(m => m.getName()).sort(),
  }
}

const read = async () => {
  const doc = await io.read(`${dir}/${id}-raw.glb`)
  doc.setLogger(new Logger(Logger.Verbosity.WARN))
  finish(doc)
  return doc
}
const keep = {propertyTypes: [PropertyType.ACCESSOR, PropertyType.MESH, PropertyType.TEXTURE], keepUniqueNames: true}

// --- Web ---
let doc = await read()
const before = {...summary(doc), triangles: tris(doc)}
await doc.transform(resample(), dedup(keep), prune({keepLeaves: true, keepAttributes: true}), weld(), quantize({quantizePosition: 16, quantizeNormal: 16, quantizeTexcoord: 12}))
for (const n of doc.getRoot().listNodes()) if (!n.getName() && n.getMesh()) n.setName(n.getMesh().getName() + '_mesh')
await io.write(`${dir}/${id}.glb`, doc)
const back = await io.read(`${dir}/${id}.glb`)
assert.deepEqual({...summary(back), triangles: tris(back)}, before)

// --- Light: join what moves together and shares a material, then thin it to the finest detail that fits ---
doc = await read()
await doc.transform(prune({keepLeaves: true, keepAttributes: true}))
const hasPicture = m => [m.getBaseColorTexture(), m.getEmissiveTexture(), m.getNormalTexture(), m.getMetallicRoughnessTexture(), m.getOcclusionTexture()].some(Boolean)
const moving = new Set(doc.getRoot().listAnimations().flatMap(a => a.listChannels().map(c => c.getTargetNode())))
for (const parent of doc.getRoot().listNodes()) {
  const groups = new Map()
  for (const n of parent.listChildren()) {
    if (!n.getMesh() || n.getName().startsWith('Lamp_') || moving.has(n) || n.listChildren().length) continue
    assert.deepEqual([...n.getMatrix()].map(v => +v.toFixed(5)), [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1], n.getName())
    for (const p of n.getMesh().listPrimitives()) {
      const m = p.getMaterial()
      const keep = ['POSITION', 'NORMAL', ...hasPicture(m) ? ['TEXCOORD_0'] : []]
      for (const s of p.listSemantics()) if (!keep.includes(s)) p.setAttribute(s, null)
      groups.set(m, [...groups.get(m) ?? [], p])
    }
    n.dispose()
  }
  for (const [m, prims] of groups) {
    const name = `${parent.getName()}_${m.getName().replace(/\W+/g, '_')}`
    const p = prims.length > 1 ? joinPrimitives(prims) : prims[0]
    parent.addChild(doc.createNode(name).setMesh(doc.createMesh(name).addPrimitive(p)))
  }
}
await doc.transform(prune({keepLeaves: true, keepAttributes: true}), weld())
await MeshoptSimplifier.ready
const jobs = doc.getRoot().listMeshes().flatMap(m => m.listPrimitives().map(p => ({
  p, most: m.getName().startsWith('Lamp_') ? .00015 : hasPicture(p.getMaterial()) || /letter|badge|logo|name|script|decal/i.test(p.getMaterial().getName()) ? .0004 : 1, index: new Uint32Array(p.getIndices().getArray()),
  pos: new Float32Array(p.getAttribute('POSITION').getArray()), nrm: new Float32Array(p.getAttribute('NORMAL').getArray()),
})))
const thin = (j, error) => MeshoptSimplifier.simplifyWithAttributes(j.index, j.pos, 3, j.nrm, 3, [.004, .004, .004], null, 0,
  Math.min(error, j.most), ['ErrorAbsolute', 'Prune', 'Permissive'])[0]
const count = e => jobs.reduce((n, j) => n + thin(j, e).length / 3, 0)
let lo = 0, hi = .012
for (let i = 0; i < 9; i++) { const mid = (lo + hi) / 2; count(mid) > LIGHT_TRIANGLES ? lo = mid : hi = mid }
for (const j of jobs) {
  const idx = thin(j, hi)
  j.p.getIndices().setArray(idx.length ? idx : j.index.slice(0, 3))
}
for (const j of jobs) compactPrimitive(j.p)
await doc.transform(resample(), dedup(keep), prune({keepLeaves: true, keepAttributes: true}))
await io.write(`${dir}/${id}-light.glb`, doc)
const light = await io.read(`${dir}/${id}-light.glb`)
const s = summary(light)
assert.deepEqual(s.pivots, before.pivots)
assert.deepEqual(s.clips, before.clips)

// --- Collision ---
const col = await io.read(`${dir}/${id}-collision-raw.glb`)
col.setLogger(new Logger(Logger.Verbosity.WARN))
Object.assign(col.getRoot().getAsset(), {generator: 'Indian Vehicles rig'})
for (const m of col.getRoot().listMeshes()) for (const p of m.listPrimitives()) for (const a of ['NORMAL', 'TEXCOORD_0']) p.setAttribute(a, null)
await col.transform(weld(), prune({keepLeaves: true}))
await io.write(`${dir}/${id}-collision.glb`, col)

const size = async f => (await stat(`${dir}/${f}`)).size
const out = {id, triangles: before.triangles, bytes: await size(`${id}.glb`), light_triangles: tris(light), light_error_mm: +(hi * 1000).toFixed(2),
  light_draws: light.getRoot().listMeshes().reduce((n, m) => n + m.listPrimitives().length, 0), light_bytes: await size(`${id}-light.glb`),
  collision_triangles: tris(col), clips: before.clips.length}
await writeFile(`${dir}/${id}-rig.json`, JSON.stringify({...rig, pack: out}, null, 1))
console.log(JSON.stringify(out))
