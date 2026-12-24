// Turn the model on screen into download files, in the browser. Doors are exported closed and lamps off, in real-world size.
import * as THREE from './three/three.module.js'
import {GLTFExporter} from './three/addons/exporters/GLTFExporter.js'
import {zip} from './three/addons/libs/fflate.module.js'

const enc = new TextEncoder()
const rest = () => new Promise(r => setTimeout(r))
const zipUp = files => new Promise((ok, no) => zip(files, {level: 5}, (e, d) => e ? no(e) : ok(new Blob([d]))))
const safe = s => s.replace(/[^A-Za-z0-9]+/g, '_')

// The web model stores compact integers, which some programs cannot read. Give every copy plain floats.
function plain(attr, size) {
  const out = new Float32Array(attr.count * size)
  for (let i = 0; i < attr.count; i++) for (let k = 0; k < size; k++) out[i * size + k] = attr.getComponent(i, k)
  return new THREE.BufferAttribute(out, size)
}
const isLit = o => /^Lamp_.*_On$/.test(o.name)
function copyOf(root) {
  const made = new Map(), drop = []
  const copy = root.clone(true)
  copy.position.set(0, 0, 0)
  copy.rotation.set(0, 0, 0)
  copy.traverse(o => {
    if (o.userData.helper) { drop.push(o); return }
    // Parts go back to where they rest, and lamps are switched off.
    if (o.userData.rest) o.quaternion.fromArray(o.userData.rest)
    if (o.userData.home) o.position.copy(o.userData.home)
    if (isLit(o)) o.scale.setScalar(0)
    for (const k of ['rest', 'home', 'radius']) delete o.userData[k]
    if (!o.isMesh) return
    // Compact models carry a scale on each part. Work it into the points, so that every part ends at a plain scale of 1.
    o.updateMatrix()
    const from = o.geometry, bake = !o.children.length && !isLit(o), key = from.uuid + (bake ? o.matrix.elements.join() : '')
    if (!made.has(key)) {
      const g = new THREE.BufferGeometry()
      g.setIndex(from.index)
      g.setAttribute('position', plain(from.attributes.position, 3))
      g.setAttribute('normal', plain(from.attributes.normal, 3))
      if (from.attributes.uv && (o.material.map || o.material.emissiveMap)) g.setAttribute('uv', plain(from.attributes.uv, 2))
      made.set(key, bake ? g.applyMatrix4(o.matrix) : g)
    }
    o.geometry = made.get(key)
    if (bake) { o.position.set(0, 0, 0); o.quaternion.identity(); o.scale.setScalar(1) }
  })
  for (const o of drop) o.removeFromParent()
  copy.updateMatrixWorld(true)
  return copy
}
// Every triangle corner in world space, mesh by mesh.
function* meshes(root) {
  const list = []
  root.traverse(o => { if (o.isMesh && !isLit(o) && !isLit(o.parent)) list.push(o) })
  for (const o of list) {
    const flip = o.matrixWorld.determinant() < 0
    const g = o.geometry.clone().applyMatrix4(o.matrixWorld)
    yield {name: o.name || o.parent?.name || 'Part', material: o.material, pos: g.attributes.position.array, nor: g.attributes.normal.array, index: g.index.array, flip}
  }
}

export async function glb({model, clips}, name) {
  const data = await new GLTFExporter().parseAsync(copyOf(model), {binary: true, trs: true, animations: clips})
  return zipUp({[name + '.glb']: new Uint8Array(data)})
}

export async function obj({model}, name, onStep) {
  const mats = new Map(), parts = [`# ${name}, metres, Y up\nmtllib ${name}.mtl\n`].map(s => enc.encode(s))
  const list = [...meshes(copyOf(model))]
  let base = 1, done = 0
  for (const m of list) {
    const id = safe(m.material.name || 'Material')
    mats.set(id, m.material)
    let s = [`o ${safe(m.name)}_${done}\n`]
    const flush = () => { parts.push(enc.encode(s.join(''))); s = [] }
    for (let i = 0; i < m.pos.length; i += 3) { s.push(`v ${m.pos[i].toFixed(5)} ${m.pos[i + 1].toFixed(5)} ${m.pos[i + 2].toFixed(5)}\n`); if (s.length > 5e4) flush() }
    for (let i = 0; i < m.nor.length; i += 3) { s.push(`vn ${m.nor[i].toFixed(3)} ${m.nor[i + 1].toFixed(3)} ${m.nor[i + 2].toFixed(3)}\n`); if (s.length > 5e4) flush() }
    s.push(`usemtl ${id}\n`)
    for (let i = 0; i < m.index.length; i += 3) {
      const a = m.index[i] + base, b = m.index[i + (m.flip ? 2 : 1)] + base, c = m.index[i + (m.flip ? 1 : 2)] + base
      s.push(`f ${a}//${a} ${b}//${b} ${c}//${c}\n`)
      if (s.length > 5e4) flush()
    }
    flush()
    base += m.pos.length / 3
    onStep(++done / list.length)
    await rest()
  }
  const mtl = [...mats].map(([id, m]) => {
    const c = m.color.clone().convertLinearToSRGB().toArray().map(v => v.toFixed(4)).join(' ')
    return `newmtl ${id}\nKd ${c}\nKs 0.5 0.5 0.5\nNs ${Math.round((1 - m.roughness) * 900) + 10}\nPr ${m.roughness.toFixed(2)}\nPm ${m.metalness.toFixed(2)}\nd ${m.transparent ? m.opacity.toFixed(2) : 1}\nillum 2\n`
  }).join('\n')
  const all = new Uint8Array(parts.reduce((n, p) => n + p.length, 0))
  let at = 0
  for (const p of parts) { all.set(p, at); at += p.length }
  return zipUp({[name + '.obj']: all, [name + '.mtl']: enc.encode(mtl)})
}

// Binary STL in millimetres with Z up, as slicers and CAD programs expect.
export async function stl({model}, name, onStep) {
  const list = [...meshes(copyOf(model))]
  const count = list.reduce((n, m) => n + m.index.length / 3, 0)
  const view = new DataView(new ArrayBuffer(84 + count * 50))
  enc.encodeInto(name + ', millimetres, Z up', new Uint8Array(view.buffer, 0, 80))
  view.setUint32(80, count, true)
  let at = 84, done = 0
  for (const m of list) {
    for (let i = 0; i < m.index.length; i += 3) {
      const p = [0, m.flip ? 2 : 1, m.flip ? 1 : 2].map(k => { const v = m.index[i + k] * 3; return [m.pos[v] * 1000, -m.pos[v + 2] * 1000, m.pos[v + 1] * 1000] })
      const u = p[1].map((v, k) => v - p[0][k]), w = p[2].map((v, k) => v - p[0][k])
      const n = [u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0]], l = Math.hypot(...n) || 1
      for (const v of [n.map(x => x / l), ...p]) for (const x of v) { view.setFloat32(at, x, true); at += 4 }
      at += 2
    }
    onStep(++done / list.length)
    await rest()
  }
  return new Blob([view.buffer])
}
