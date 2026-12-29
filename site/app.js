import {VEHICLES as CARS} from './vehicles.js'

// three.js loads inside start(), so a failed library load shows the still render instead of a stuck loader.
let THREE, GLTFLoader, OrbitControls, TARGET

{
const $ = s => document.querySelector(s)
const $$ = s => [...document.querySelectorAll(s)]
const canvas = $('#view')
const notes = $('#notes'), get = $('#get')
const busy = () => notes.open || get.open
const url = name => new URL(name, document.baseURI).href
const reduceMotion = matchMedia('(prefers-reduced-motion: reduce)')
const rad = d => d * Math.PI / 180

// Azimuth around the vertical axis and elevation, in degrees. The car's nose points along +x.
const VIEWS = {front: [122, 8], side: [0, 4], rear: [-55, 10], top: [0, 89.4]}

function select(selector, chosen) {
  for (const el of $$(selector)) el.setAttribute('aria-pressed', String(el === chosen))
}
function esc(v) { return String(v).replace(/[&<>"']/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'}[c])) }

const fromHash = () => { const id = location.hash.slice(1); return Object.hasOwn(CARS, id) ? id : null }
let carId = fromHash() ?? 'ambassador'
const car = () => CARS[carId]

// The garage strip: side views of every vehicle, all drawn at one scale. Cars and bikes are switched in the header.
const hasBikes = Object.values(CARS).some(c => c.kind === 'bike')
$('#kinds').hidden = !hasBikes
$('header').classList.toggle('solo', !hasBikes)
const lastOf = {}
function showGarage() {
  const kind = car().kind
  if ($('#garage').dataset.kind === kind) return
  $('#garage').dataset.kind = kind
  for (const b of $$('[data-kind]:not(#garage)')) b.setAttribute('aria-pressed', String(b.dataset.kind === kind))
  $('#garage').replaceChildren(...Object.entries(CARS).filter(([, c]) => c.kind === kind).map(([id, c]) => {
    const b = document.createElement('button'), img = document.createElement('img'), name = document.createElement('span')
    Object.assign(b, {type: 'button', id: 'tab-' + id})
    b.dataset.car = id
    b.setAttribute('role', 'tab')
    b.setAttribute('aria-controls', 'stage')
    Object.assign(img, {alt: '', src: url(`thumb-${id}.png`), width: 132, height: 52})
    name.textContent = c.name
    b.append(img, name)
    b.addEventListener('click', () => switchTo(id))
    return b
  }))
}
$('#garage').addEventListener('keydown', e => {
  const tabs = $$('[data-car]'), i = tabs.indexOf(e.target)
  const next = {ArrowRight: i + 1, ArrowLeft: i - 1, Home: 0, End: tabs.length - 1}[e.key]
  if (i < 0 || next === undefined) return
  e.preventDefault()
  e.stopPropagation()
  const to = tabs[(next + tabs.length) % tabs.length]
  to.focus()
  switchTo(to.dataset.car)
})
for (const b of $$('#kinds button')) b.addEventListener('click', () => {
  if (b.dataset.kind !== car().kind) switchTo(lastOf[b.dataset.kind] ?? Object.keys(CARS).find(id => CARS[id].kind === b.dataset.kind))
})
let toastTimer = 0
function toast(text) {
  $('#toast').textContent = text
  $('#toast').hidden = false
  clearTimeout(toastTimer)
  toastTimer = setTimeout(() => { $('#toast').hidden = true }, 6000)
}

// Build notes: renders and measured figures, independent of WebGL.
function showShot(btn) {
  select('[data-shot]', btn)
  $('#shot').src = url(car().prefix + btn.dataset.shot + '.jpg')
}
for (const b of $$('[data-shot]')) b.addEventListener('click', () => showShot(b))
$('#open-notes').addEventListener('click', () => {
  showShot($('[data-shot][aria-pressed=true]') ?? $('[data-shot]'))
  notes.showModal()
})
for (const d of [notes, get]) {
  d.querySelector('[data-close]').addEventListener('click', () => d.close())
  // Close on the backdrop only when the press also started there, so selecting text never closes it.
  let downOnBackdrop = false
  d.addEventListener('pointerdown', e => { downOnBackdrop = e.target === d })
  d.addEventListener('click', e => { if (downOnBackdrop && e.target === d) d.close(); downOnBackdrop = false })
}
$('#retry').addEventListener('click', () => location.reload())

const stats = {}
function showStats() {
  const id = carId
  ;(stats[id] ??= fetch(url(car().prefix + 'stats.json')).then(r => r.json())).then(s => {
    if (id !== carId) return
    const max = Math.max(...s.dimensions.map(d => Math.max(d.model, d.real)))
    $('#bars').innerHTML = s.dimensions.map(d => `<div class="bar-row"><span>${esc(d.label)}</span>
      <div class="track"><i style="width:${(d.model / max * 100).toFixed(1)}%"></i><b style="left:calc(${(d.real / max * 100).toFixed(1)}% - 1.5px)"></b></div>
      <span>${d.model.toFixed(2)} m · real ${d.real.toFixed(2)} m</span></div>`).join('')
    $('#figures').innerHTML = s.figures.map(f => `<div><strong>${esc(f.value)}</strong><span>${esc(f.label)}</span></div>`).join('')
  }).catch(() => {})
}

// Everything that names the car follows the selected tab.
function showText() {
  const c = car()
  lastOf[c.kind] = carId
  showGarage()
  for (const t of $$('[data-car]')) {
    const on = t.dataset.car === carId
    t.setAttribute('aria-selected', String(on))
    t.tabIndex = on ? 0 : -1
    if (on) { const g = $('#garage'); g.scrollTo({left: t.offsetLeft - g.offsetLeft - (g.clientWidth - t.offsetWidth) / 2, behavior: reduceMotion.matches ? 'auto' : 'smooth'}) }
  }
  $('#car-name').textContent = c.name
  $('#tagline').textContent = c.tagline
  $('#years').textContent = c.years
  const st = $('#stage').style
  st.setProperty('--hue', c.stage)
  st.setProperty('--type', c.ink === 'dark' ? '#171a19' : '#fffdf6')
  // Room for the name in letter widths, so short names do not grow taller than the stage.
  st.setProperty('--n', Math.max(5, c.name.length))
  $('#move-name').textContent = c.kind === 'bike' ? 'Steer' : 'Doors'
  $('#move-icon').setAttribute('d', c.kind === 'bike' ? 'M3 8h4l3 3h4l3-3h4M12 11v9m-3 0h6' : 'M4 20v-9l6-7h10v16zM4 11h16m-6 3h3')
  for (const el of $$('[data-for]')) el.hidden = el.dataset.for !== carId
  for (const el of $$('[data-kind-only]')) el.hidden = el.dataset.kindOnly !== c.kind
  for (const el of $$('.car-name')) el.textContent = c.name
  canvas.setAttribute('aria-label', `3D view of the ${c.name}. Drag or use the arrow keys to orbit, scroll or press plus and minus to zoom, Home to reset.`)
  $('#fallback img').alt = `Cycles render of the ${c.name} from the front left`
  $('#shot').alt = `Cycles render of the ${c.name}`
  document.title = `${c.name} · Indian Vehicles`
  if (notes.open) showShot($('[data-shot][aria-pressed=true]') ?? $('[data-shot]'))
  else $('#shot').removeAttribute('src')
  showStats()
}
showText()

let fellBack = false
// Which step was running, so a failure can say what really went wrong.
let stageOf = 'library'
const REASONS = {
  library: 'The 3D code did not load. Check your connection and try again.',
  webgl: 'This browser or app has 3D graphics (WebGL 2) turned off or does not support it. Try Chrome, Edge, Safari or Firefox.',
  model: 'The 3D model did not download. Check your connection and try again.',
  lost: 'Your device stopped the 3D view, usually because memory ran low. Close other tabs or apps and try again.',
  scene: 'The 3D view hit an error.',
}
function fallback(reason) {
  if (fellBack) return
  fellBack = true
  console.error(reason)
  document.body.classList.remove('ready', 'swap')
  document.body.classList.add('fallen')
  canvas.hidden = true
  const detail = String(reason?.message ?? reason).replace(/https?:\S+/g, '').slice(0, 140)
  $('#why').textContent = `${REASONS[stageOf]} Showing a still render instead. (${stageOf}: ${detail})`
  $('#loading').hidden = true
  $('#fallback img').src = url(car().prefix + 'front-left.jpg')
  $('#fallback').hidden = false
}

// Tabs work before WebGL starts, so the still render and notes follow them on a fallen-back page too.
let onSwitch = null
function switchTo(id) {
  if (id === carId || !Object.hasOwn(CARS, id)) return
  carId = id
  history.replaceState(null, '', '#' + id)
  showText()
  if (fellBack) $('#fallback img').src = url(car().prefix + 'front-left.jpg')
  onSwitch?.(id)
}
addEventListener('hashchange', () => { const id = fromHash(); if (id) switchTo(id) })

// The model on stage, or null while one is loading or when 3D is unavailable.
let onStage = () => null
// Downloads. Two formats are built here from the model on screen; FBX and Blender files are made by BlenderCLI.
const FORMATS = [
  ['GLB', 'Works almost everywhere: Blender, Unity, Unreal, Godot, Windows 3D Viewer, web pages. Lamps, moving parts and animation clips are ready to use.', 'glb', 'zip'],
  ['FBX', 'Maya, 3ds Max, Cinema 4D, Unity and Unreal. In the first paint, with lamps, moving parts and one take for each clip.', 'fbx', 'zip'],
  ['Blender', 'The original scene with named parts, lamps, lights and clips. Saved by Blender 5.4; in an older version, use GLB.', 'blend', 'zip'],
  ['Game', 'A light GLB of about 130,000 triangles with the same lamps, moving parts and clips, a collision model and a guide.', 'light', 'zip'],
  ['OBJ', 'Older and simpler 3D programs. Doors shut, with basic colours.', 'obj', 'zip'],
  ['STL', 'Slicers and CAD, in millimetres, no colours. Made of many shells, so repair and thicken it before 3D printing.', 'stl', 'stl'],
]
let saver
// On its own website the page saves with an ordinary download link; inside Claude it must ask the app.
const byLink = {save: async ({filename, data}) => {
  const a = document.createElement('a'), address = URL.createObjectURL(data)
  Object.assign(a, {href: address, download: filename})
  a.click()
  setTimeout(() => URL.revokeObjectURL(address), 60000)
}}
const canSave = () => saver ??= window.claude?.use ? Promise.resolve(window.claude.use('downloads')).catch(() => null) : Promise.resolve(byLink)
const say = text => { $('#get-status').textContent = text }
async function fetchFile(address, onStep) {
  const r = await fetch(address)
  if (!r.ok) throw Error(`HTTP ${r.status}`)
  const total = +r.headers.get('content-length'), parts = []
  let got = 0
  for (const reader = r.body.getReader();;) {
    const {done, value} = await reader.read()
    if (done) return new Blob(parts)
    parts.push(value)
    got += value.length
    if (total) onStep(Math.min(1, got / total))
  }
}
const why = {declined: 'Download cancelled.', rate_limited: 'Another download is waiting for your answer. Finish that one, then try again.',
  too_large: 'This file is too large for this app. Open the page in a browser to save it.',
  host_unavailable: 'This app cannot save files. Open the page in a browser to save it.', extension_not_enabled: 'This format is not available here.'}
let making = false
async function download(type, ext, button) {
  const c = car()
  if (making || (!c[type] && !onStage())) return
  making = true
  const name = c.full.replace(/ /g, '-')
  const step = f => { button.textContent = Math.round(f * 100) + '%' }
  for (const b of $$('#formats button')) b.disabled = true
  button.textContent = 'Preparing'
  say('')
  try {
    const out = await canSave()
    if (!out) { say('Downloads only work for people signed in to Claude who can open this page there.'); return }
    let data
    if (c[type]) data = await fetchFile(c[type], step)
    else data = await (await import('./export.js?v=7'))[type](onStage(), name, step)
    button.textContent = 'Saving'
    await out.save({filename: `${name}${ext === 'zip' ? '-' + type : ''}.${ext}`, data})
    say(`Saved the ${c.full} (${(data.size / 2 ** 20).toFixed(0)} MB).`)
  } catch (e) {
    if (!why[e?.code]) console.error(e)
    say(why[e?.code] ?? 'That download did not work. Try again, or pick another format.')
  } finally {
    making = false
    for (const b of $$('#formats button')) { b.disabled = false; b.textContent = 'Download' }
  }
}
$('#open-get').addEventListener('click', () => {
  canSave()
  say(onStage() ? '' : fellBack ? 'GLB, OBJ and STL need the 3D view, which could not start here.' : 'GLB, OBJ and STL appear once the vehicle has loaded.')
  $('#get-intro').hidden = !onStage()
  $('#get-paint').textContent = $('#paint-name').textContent.toLowerCase()
  $('#formats').replaceChildren(...FORMATS.filter(([, , type]) => ['fbx', 'blend', 'light'].includes(type) ? car()[type] : onStage()).map(([label, text, type, ext]) => {
    const li = document.createElement('li'), s = document.createElement('strong'), p = document.createElement('span'), b = document.createElement('button')
    s.textContent = label
    p.textContent = text
    Object.assign(b, {type: 'button', textContent: 'Download'})
    b.setAttribute('aria-label', `Download ${label}`)
    b.addEventListener('click', () => download(type, ext, b))
    li.append(s, p, b)
    return li
  }))
  get.showModal()
})
async function start() {
  stageOf = 'library'
  ;[THREE, {GLTFLoader}, {OrbitControls}] = await Promise.all([
    import('./three/three.module.js'), import('./three/addons/loaders/GLTFLoader.js'),
    import('./three/addons/controls/OrbitControls.js')])
  TARGET = new THREE.Vector3(0, .82, 0)
  stageOf = 'webgl'
  // Some phones refuse the demanding settings, so ask again for less before giving up.
  const wants = [{antialias: true, powerPreference: 'high-performance'}, {antialias: true}, {antialias: false, powerPreference: 'low-power'}]
  let context = null
  for (const w of wants) if (context = canvas.getContext('webgl2', {alpha: true, depth: true, premultipliedAlpha: true, ...w})) break
  if (!context) throw Error('no WebGL 2 context')
  const renderer = new THREE.WebGLRenderer({canvas, context, alpha: true})
  stageOf = 'scene'
  // Neutral keeps white and cream paint white; ACES greys it out.
  renderer.toneMapping = THREE.NeutralToneMapping
  renderer.toneMappingExposure = .95
  const scene = new THREE.Scene()
  const camera = new THREE.PerspectiveCamera(24, 1, .05, 80)
  const controls = new OrbitControls(camera, canvas)
  Object.assign(controls, {enablePan: false, rotateSpeed: .7, zoomSpeed: .8, autoRotateSpeed: .9,
    maxPolarAngle: Math.PI / 2 - .02, minPolarAngle: .005})
  controls.target.copy(TARGET)

  // A car studio: one long soft box overhead, a low strip along each side, a panel at each end and a pale floor. Every edge
  // is soft, so highlights run smoothly along the bodywork.
  // Modern cars get a crisper room: a dark band under the horizon and sharper side strips, which show off metallic paint.
  const studio = modern => {
    const W = 512, H = 256, data = new Uint16Array(W * H * 4), half = THREE.DataUtils.toHalfFloat, S = THREE.MathUtils.smoothstep
    for (let j = 0; j < H; j++) for (let i = 0; i < W; i++) {
      const el = ((j + .5) / H - .5) * Math.PI, az = ((i + .5) / W - .5) * 2 * Math.PI
      const x = Math.cos(el) * Math.cos(az), y = Math.sin(el), z = Math.cos(el) * Math.sin(az)
      let v = y < 0 ? (modern ? .10 + .22 * S(-y, .04, .55) : .30 - .10 * S(-y, 0, .5)) : (modern ? .20 : .16) + .16 * S(y, .02, .75)
      if (y > .05) v += 7 * (1 - S(Math.abs(x / y), .7, 2.4)) * (1 - S(Math.abs(z / y + .25), .15, .6))
      // Dimmer straight overhead, so roofs and sunroofs keep their colour when seen from above.
      if (modern && y > .05) v *= 1 - .82 * (1 - S(Math.hypot(x, z) / y, .22, .62))
      const side = Math.abs(z) / Math.hypot(x, z), end = Math.abs(x) / Math.hypot(x, z)
      v += modern ? 2.2 * S(side, .55, .80) * S(y, .09, .17) * (1 - S(y, .36, .48)) : 1.5 * S(side, .60, .92) * S(y, .10, .26) * (1 - S(y, .34, .56))
      v += 1.1 * S(end, .84, .98) * S(y, .10, .30) * (1 - S(y, .40, .70))
      const o = (j * W + i) * 4
      data[o] = half(v); data[o + 1] = half(v * .995); data[o + 2] = half(v * .985); data[o + 3] = half(1)
    }
    const t = new THREE.DataTexture(data, W, H, THREE.RGBAFormat, THREE.HalfFloatType)
    t.mapping = THREE.EquirectangularReflectionMapping
    t.minFilter = t.magFilter = THREE.LinearFilter
    t.needsUpdate = true
    return t
  }
  const environment = modern => {
    const pmrem = new THREE.PMREMGenerator(renderer), sky = studio(modern)
    const tex = pmrem.fromEquirectangular(sky).texture
    sky.dispose()
    pmrem.dispose()
    return tex
  }
  let rooms = {}
  const setRoom = modern => { scene.environment = rooms[+modern] ??= environment(modern) }
  setRoom(false)
  scene.environmentIntensity = .95
  const key = new THREE.DirectionalLight('#fff6ea', 1.1)
  key.position.set(2, 6, 3)
  scene.add(key)

  // Night: lamps light the floor ahead, and the room lights go down.
  const glowTex = (() => {
    const c = document.createElement('canvas')
    c.width = c.height = 128
    const g = c.getContext('2d'), r = g.createRadialGradient(64, 64, 0, 64, 64, 64)
    r.addColorStop(0, '#fff'); r.addColorStop(.18, '#ffffff90'); r.addColorStop(.5, '#ffffff20'); r.addColorStop(1, '#fff0')
    g.fillStyle = r; g.fillRect(0, 0, 128, 128)
    return new THREE.CanvasTexture(c)
  })()
  const beamFor = colour => new THREE.ShaderMaterial({
    transparent: true, depthWrite: false, uniforms: {power: {value: 0}, tint: {value: new THREE.Color(...colour)}},
    vertexShader: 'varying vec2 vUv;void main(){vUv=uv;gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);}',
    fragmentShader: `varying vec2 vUv;uniform float power;uniform vec3 tint;void main(){float w=.1+.4*vUv.x;float y=abs(vUv.y-.5)/w;
      float a=exp(-y*y*2.2)*smoothstep(0.,.1,vUv.x)*pow(1.-vUv.x,1.5);gl_FragColor=vec4(tint,min(1.,a*.62*power));}`,
  })
  const beamMaterials = {filament: beamFor([1, .9, .68]), led: beamFor([.9, .95, 1])}
  // Lamps come with the model: a lit copy of each lens, hidden by a scale of zero, and a mount that marks its middle.
  // The size of the glow around a lit lamp, in metres, and how strong it is.
  const GLOW = {low_beam: [.75, 1], high_beam: [.95, 1], tail: [.45, .7], brake: [.7, 1], indicator: [.34, .9], position: [.2, .5]}
  const nearer = s => { s.vertexShader = s.vertexShader.replace(/gl_Position = projectionMatrix \* mvPosition;/, `gl_Position = projectionMatrix * mvPosition;
    vec4 near = projectionMatrix * vec4(mvPosition.xy, mvPosition.z + .3, 1.); gl_Position.z = near.z / near.w * gl_Position.w;`) }
  // A lamp shines one way: its glow dies away as the camera goes round behind it.
  function facing({glow, faces, wide}) {
    const c = camera.position, t = controls.target, d = Math.hypot(c.x - t.x, c.z - t.z) || 1
    const on = faces * (c.x - t.x) / d + (wide ? .5 : .12)
    return THREE.MathUtils.smoothstep(on, 0, .45)
  }
  function addLamps(out, facts, steering) {
    const {rig, model} = out
    out.lamps = {}
    out.beams = []
    rig.updateMatrixWorld(true)
    for (const [name, l] of Object.entries(facts.lamps)) {
      const node = model.getObjectByName(l.on_node), mount = model.getObjectByName(l.mount_node)
      const job = l.function === 'indicator' ? (name.endsWith('L') ? 'left' : 'right') : l.function
      const lamp = {node, glow: null, strength: 0}
      ;(out.lamps[job] ??= []).push(lamp)
      const g = GLOW[l.function]
      if (g) {
        lamp.glow = new THREE.Sprite(new THREE.SpriteMaterial({map: glowTex, color: new THREE.Color(...l.colour_linear), transparent: true, depthWrite: false, opacity: 0}))
        // Compare depth as if the glow were a little nearer, so the lamp's own bodywork does not slice through it.
        lamp.glow.material.onBeforeCompile = nearer
        lamp.glow.material.customProgramCacheKey = () => 'glow'
        lamp.faces = Math.sign(mount.getWorldPosition(new THREE.Vector3()).x) || 1
        lamp.wide = l.function === 'indicator'
        lamp.strength = g[1]
        lamp.glow.scale.setScalar(g[0])
        lamp.glow.renderOrder = 5
        lamp.glow.visible = false
        lamp.glow.userData.helper = true
        lamp.glow.position.set(0, 0, -.03)
        mount.add(lamp.glow)
      }
      if (l.function !== 'low_beam') continue
      const at = mount.getWorldPosition(new THREE.Vector3())
      const beam = new THREE.Mesh(new THREE.PlaneGeometry(4.2, 2.4).translate(2.1, 0, 0), beamMaterials[l.technology])
      beam.rotation.x = -Math.PI / 2
      beam.position.set(at.x, .003, at.z)
      beam.renderOrder = -1
      beam.userData.shared = true
      rig.add(beam)
      // A motorcycle's lamp turns with its bars.
      if (steering) out.beams.push([beam, beam.position.clone()])
    }
  }

  const paintFor = (name, modern) => new THREE.MeshPhysicalMaterial({name, clearcoat: 1, metalness: 0,
    ...(modern ? {roughness: .38, specularIntensity: .6, clearcoatRoughness: .02, userData: {flake: true}} : {roughness: .42, specularIntensity: .35, clearcoatRoughness: .04})})

  // Contact shadow computed from the same distance field as each body.
  const ground = new THREE.Mesh(new THREE.PlaneGeometry(6.4, 3.2), new THREE.ShaderMaterial({
    transparent: true, depthWrite: false,
    uniforms: {map: {value: null}, strength: {value: .82}},
    vertexShader: 'varying vec2 vUv;void main(){vUv=uv;gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);}',
    fragmentShader: `varying vec2 vUv;uniform sampler2D map;uniform float strength;
      void main(){vec2 e=min(vUv,1.-vUv);float fade=smoothstep(0.,.12,min(e.x,e.y*2.));
      float s=1.-texture2D(map,vUv).r;gl_FragColor=vec4(vec3(.02,.018,.015),strength*s*fade);}`,
  }))
  ground.rotation.x = -Math.PI / 2
  ground.position.y = .001
  ground.renderOrder = -2

  // Load with real progress: each model is several megabytes. Loaded cars are kept, so tabs switch instantly after.
  const loaded = {}
  const recent = []
  // Keep the last few vehicles for instant switching and free the rest: phones run out of memory otherwise.
  const KEEP = matchMedia('(pointer: coarse)').matches ? 2 : 4
  function remember(id) {
    if (recent.includes(id)) recent.splice(recent.indexOf(id), 1)
    recent.unshift(id)
    for (const old of recent.splice(KEEP)) loaded[old]?.then(v => {
      if (v === current || recent.includes(old)) return
      delete loaded[old]
      const mats = new Set()
      v.rig.traverse(o => { if (o.isSprite) mats.add(o.material); else if (o.isMesh) { o.geometry.dispose(); if (!o.userData.shared) mats.add(o.material) } })
      for (const m of mats) { m.emissiveMap?.dispose(); m.dispose() }
      v.shadowTex.dispose()
    }).catch(() => {})
  }
  let announced = -1
  function progressFor(name) {
    return e => {
      if (!e.total) return
      const p = e.loaded / e.total
      $('#load-bar').style.width = (p * 100).toFixed(1) + '%'
      $('#load-text').textContent = p < 1 ? `Loading the ${name} · ${(e.loaded / 2 ** 20).toFixed(1)} of ${(e.total / 2 ** 20).toFixed(1)} MB` : 'Opening the garage'
      const step = Math.floor(p * 4)
      if (step !== announced) { announced = step; $('#load-status').textContent = `Loading ${step * 25}%` }
    }
  }
  function prepare(id) {
    const c = CARS[id]
    const onProgress = progressFor(c.name)
    // Try twice, since a long download on a phone can drop. The local copy is only for running the page from disk.
    const fetchModel = address => new GLTFLoader().loadAsync(address, onProgress)
    const address = c.asset ?? url(c.file)
    const model = fetchModel(address).catch(e => /^(localhost|127\.0\.0\.1)$/.test(location.hostname) ? fetchModel(url(c.file))
      : new Promise(r => setTimeout(r, 1500)).then(() => fetchModel(address)))
      .catch(e => { e.stageOf = 'model'; throw e })
    const shadow = new THREE.TextureLoader().loadAsync(url(c.prefix + 'ground.png'))
    return Promise.all([model, shadow]).then(([gltf, shadowTex]) => {
      shadowTex.colorSpace = THREE.NoColorSpace
      const out = {kind: c.kind, model: gltf.scene, clips: gltf.animations, shadowTex, roof: null, plate: null}
      gltf.scene.traverse(o => {
        if (!o.isMesh) return
        const m = o.material
        // Each lamp has a material of its own; it remembers which one it was made from.
        const was = m.userData.source_material ?? m.name
        if (/ roof paint$/.test(m.name)) {
          out.roof ??= paintFor(m.name, c.modern)
          o.material = out.roof
          return
        }
        if (/ paint$/.test(m.name)) {
          out.paint ??= paintFor(m.name, c.modern)
          o.material = out.paint
          return
        }
        switch (was) {
          case 'Glass': case 'Smoked glass':
            if (c.modern) {
              if (was === 'Glass') {
                Object.assign(m, {transmission: 0, transparent: true, opacity: .74, roughness: .01, metalness: .1, depthWrite: false})
                m.color.set('#0b0f10')
              }
              o.renderOrder = 2
              break
            }
            Object.assign(m, {transmission: 0, transparent: true, opacity: .3, roughness: .01, metalness: .15, depthWrite: false, side: THREE.DoubleSide})
            m.color.set('#3f4b49')
            o.renderOrder = 2
            break
          case 'Headlamp glass':
            m.emissive.set('#000')
            Object.assign(m, {transmission: 0, transparent: true, opacity: .32, roughness: .03, depthWrite: false})
            o.renderOrder = 1
            break
          case 'Chrome': case 'Reflector':
            Object.assign(m, {metalness: 1, roughness: was === 'Chrome' ? .07 : .14, envMapIntensity: 1.25})
            m.color.set('#f3f3f3')
            break
          case 'Tail lamp':
            m.emissive.set('#8a0a06'); m.emissiveIntensity = .7
            break
          case 'Indicator':
            m.emissive.set('#a24c00'); m.emissiveIntensity = .4
            break
          case 'Number plate':
            out.plate = m
            break
        }
      })
      // Moving parts: each turns about the vertical axis by its angle in degrees when opened,
      // or, for a sliding door, moves out and then back by [metres back, metres out].
      const facts = gltf.scene.getObjectByName('Vehicle')?.userData.vehicle
      const find = n => gltf.scene.getObjectByName(n.replaceAll(' ', '_')) ?? gltf.scene.getObjectByName(n)
      out.moves = c.kind === 'bike' ? [[find('Steering pivot'), c.lock ?? 28]]
        : (c.doors ?? ['FL', 'FR', 'RL', 'RR']).map(n => [find(`Door ${n} hinge`), c.slide && n[0] === 'R' ? [c.slide[0], n[1] === 'L' ? c.slide[1] : -c.slide[1]] : n[1] === 'L' ? -62 : 62])
      out.wheels = (c.kind === 'bike' ? ['F', 'R'] : ['FL', 'FR', 'RL', 'RR']).map(n => find(`Axle ${n}`))
      if (!facts || !out.paint || out.moves.some(m => !m[0]) || out.wheels.some(w => !w)) throw Error(`The ${c.name} model is missing its paint or moving parts.`)
      // Bonnet, boot and tailgate: the file says which ones it has and how far they open.
      out.lids = Object.values(facts.lids ?? {}).map(l => [find(l.node), l.turn])
      out.lidNames = Object.keys(facts.lids ?? {})
      for (const o of [...out.moves, ...out.lids].map(m => m[0]).concat(out.wheels)) { o.userData.rest = o.quaternion.toArray(); o.userData.home = o.position.clone() }
      // The chain is four parts, each moved by one link pair and then back again, in step with the rear wheel.
      out.chain = Object.entries(facts.chain?.parts ?? {}).map(([n, m]) => {
        const o = find(n)
        o.userData.rest = o.quaternion.toArray(); o.userData.home = o.position.clone()
        return [o, m]
      })
      out.chainStep = facts.chain?.wheel_degrees
      // Each wheel's rolling radius is its axle's height above the road.
      gltf.scene.updateMatrixWorld(true)
      for (const w of out.wheels) w.userData.radius = Math.max(.2, w.getWorldPosition(new THREE.Vector3()).y)
      out.rig = new THREE.Group()
      out.rig.add(gltf.scene)
      addLamps(out, facts, c.kind === 'bike')
      return out
    })
  }
  const load = id => (loaded[id] ??= prepare(id).catch(e => { delete loaded[id]; throw e }))

  let current = null
  let frame = 0, last = 0, doorClock = 0, open = false, progress = 0, lidClock = 0, lidsOpen = false, lidProgress = 0, transition = null
  let base = 12, zoomed = false, trip = null, paintFade = null
  const LANE = 9
  const invalidate = () => { if (!frame && !busy() && !document.hidden) frame = requestAnimationFrame(draw) }

  const Y = new THREE.Vector3(0, 1, 0), Z = new THREE.Vector3(0, 0, 1), turnBy = new THREE.Quaternion()
  function setDoors(c, p) {
    const f = THREE.MathUtils.smootherstep(p, 0, 1)
    for (const [o, deg] of c.moves) {
      if (Array.isArray(deg)) {
        // The door first swings clear of the body side, then runs back along its rail.
        const out = THREE.MathUtils.smoothstep(p, 0, .3), back = THREE.MathUtils.smootherstep(p, .2, 1)
        o.position.set(o.userData.home.x - deg[0] * back, o.userData.home.y, o.userData.home.z - deg[1] * out)
      } else o.quaternion.fromArray(o.userData.rest).multiply(turnBy.setFromAxisAngle(o.userData.axis ?? Y, rad(deg) * f))
    }
    // Keep the pool of light flat on the road while the bars turn.
    for (const [beam, home] of c.beams) {
      const pivot = c.moves[0][0].userData.home, a = rad(c.moves[0][1]) * f
      beam.rotation.z = a
      beam.position.copy(home).sub(pivot).applyAxisAngle(Y, a).add(pivot).setY(home.y)
    }
  }
  function setLids(c, p) {
    const f = THREE.MathUtils.smootherstep(p, 0, 1)
    for (const [o, deg] of c.lids) o.quaternion.fromArray(o.userData.rest).multiply(turnBy.setFromAxisAngle(Z, -rad(deg) * f))
  }
  function showLids(c) {
    const b = $('#lids'), n = c.lidNames, bike = c.kind === 'bike'
    b.hidden = !n.length && !bike
    $('#lids-icon').setAttribute('d', bike ? 'M7 3h10M7 21h10M16 6 8 9l8 3-8 3 8 3' : 'M3 18h18v-4l-5-2H9L3 14zM9 12 18 4')
    if (bike) b.removeAttribute('aria-pressed')
    else b.setAttribute('aria-pressed', String(lidsOpen))
    if (bike) {
      $('#lids-name').textContent = 'Bounce'
      b.title = 'Press down on the suspension'
      b.setAttribute('aria-label', 'Bounce the suspension')
    }
    if (b.hidden || bike) return
    $('#lids-name').textContent = n[0]
    const all = n.join(' and ').toLowerCase()
    b.title = `Open the ${all}`
    b.setAttribute('aria-label', all[0].toUpperCase() + all.slice(1))
  }
  // Put a vehicle x metres along the road, wheels turned to match, nose tipped by the brakes.
  function drive(c, x, dip = 0) {
    c.rig.position.x = x
    c.model.rotation.z = dip
    for (const w of c.wheels) w.quaternion.fromArray(w.userData.rest).premultiply(turnBy.setFromAxisAngle(Z, -x / w.userData.radius))
    if (!c.chain.length) return
    const links = THREE.MathUtils.radToDeg(x / c.wheels.at(-1).userData.radius) / c.chainStep, part = links - Math.floor(links)
    for (const [o, {move, turn}] of c.chain) {
      if (move) o.position.copy(o.userData.home).addScaledVector(new THREE.Vector3(...move), part)
      else o.quaternion.fromArray(o.userData.rest).multiply(turnBy.setFromAxisAngle(Z, -rad(turn) * part))
    }
  }

  // Lights fade between day (0) and night (1).
  let night = 0, nightGoal = 0
  function setNight(v) {
    night = v
    scene.environmentIntensity = .95 - .8 * v
    key.intensity = 1.1 - 1.02 * v
    ground.material.uniforms.strength.value = .82
    setLamps()
  }
  // The glow follows the camera, so it is worked out again for every picture.
  function aimGlow() {
    if (!current) return
    for (const lamps of Object.values(current.lamps)) for (const lamp of lamps)
      if (lamp.glow?.visible) lamp.glow.material.opacity = lamp.strength * (.35 + .65 * night) * facing(lamp)
  }
  // What the driver has switched on. signal is 'left', 'right', 'hazard' or null; blink is the flasher relay.
  const drivers = {high: false, brake: false, signal: null}
  let blink = true, flasher = 0
  function setLamps() {
    if (!current) return
    const lights = nightGoal > 0
    const on = {position: lights, low_beam: lights, tail: lights, number_plate: lights, instruments: lights, high_beam: lights && drivers.high,
      brake: drivers.brake, left: blink && ['left', 'hazard'].includes(drivers.signal), right: blink && ['right', 'hazard'].includes(drivers.signal)}
    for (const [job, lamps] of Object.entries(current.lamps)) for (const lamp of lamps) {
      const {node, glow} = lamp
      node.scale.setScalar(on[job] ? 1 : 0)
      if (!glow) continue
      glow.visible = !!on[job]
    }
    aimGlow()
    for (const m of Object.values(beamMaterials)) m.uniforms.power.value = night * (on.high_beam ? 1.55 : 1)
    for (const c of current.rig.children) if (c.userData.shared) c.scale.x = on.high_beam ? 1.6 : 1
  }
  function press(what) {
    if (what === 'high') {
      drivers.high = !(drivers.high && nightGoal)
      if (drivers.high && !nightGoal) $('#night').click()
    } else if (what === 'brake') drivers.brake = !drivers.brake
    else {
      drivers.signal = drivers.signal === what ? null : what
      clearInterval(flasher)
      blink = true
      // 1.4 flashes a second. For people who ask for less motion the lamps stay lit instead.
      if (drivers.signal && !reduceMotion.matches) flasher = setInterval(() => { blink = !blink; setLamps(); invalidate() }, 360)
    }
    showSignals()
    setLamps()
    invalidate()
  }
  function showSignals() {
    for (const b of $$('[data-lamp]')) {
      const w = b.dataset.lamp
      b.setAttribute('aria-pressed', String(w === 'high' ? drivers.high && nightGoal > 0 : w === 'brake' ? drivers.brake : drivers.signal === w))
    }
  }
  for (const b of $$('[data-lamp]')) b.addEventListener('click', () => press(b.dataset.lamp))
  function place(az, el, dist) {
    camera.position.setFromSphericalCoords(dist, Math.PI / 2 - el, az).add(TARGET)
    camera.lookAt(TARGET)
  }
  function resize() {
    const w = canvas.clientWidth, h = canvas.clientHeight
    if (!w || !h) return
    // Never drop below one device pixel; cap the pixel budget on very large high-density screens.
    const dpr = Math.min(2, Math.max(1, devicePixelRatio))
    renderer.setPixelRatio(Math.max(1, Math.min(dpr, Math.sqrt(4.2e6 / (w * h)))))
    renderer.setSize(w, h, false)
    camera.aspect = w / h
    const portrait = h > w
    camera.fov = portrait ? 30 : 24
    camera.updateProjectionMatrix()
    const v = rad(camera.fov) / 2, hf = Math.atan(Math.tan(v) * camera.aspect)
    const next = Math.max(car().halfLength / Math.tan(hf) / (portrait ? .96 : .82), (car().kind === 'bike' ? .7 : 1.0) / Math.tan(v) / .5)
    const ratio = controls.getDistance() / base
    base = next
    controls.minDistance = base * .34
    controls.maxDistance = base * 1.6
    if (!transition) place(controls.getAzimuthalAngle(), Math.PI / 2 - controls.getPolarAngle(), base * (zoomed ? ratio : 1))
    controls.update()
    invalidate()
  }
  function draw(time) {
    frame = 0
    if (document.hidden || busy()) return
    const dt = Math.min(.05, (time - last) / 1000)
    last = time
    if (transition) {
      const t = transition
      const f = THREE.MathUtils.smootherstep(time, t.start, t.start + t.duration)
      place(t.az + t.daz * f, t.el + t.del * f, THREE.MathUtils.lerp(t.r0, t.r1, f))
      if (f === 1) transition = null
    }
    if (paintFade) {
      const k = Math.min(1, (time - paintFade.start) / 350)
      for (const [m, from, to] of paintFade.list) m.color.lerpColors(from, to, k)
      for (const [m] of paintFade.list) flake(m)
      if (k === 1) paintFade = null
    }
    if (night !== nightGoal) setNight(reduceMotion.matches ? nightGoal : THREE.MathUtils.clamp(night + Math.sign(nightGoal - night) * dt / .7, 0, 1))
    if (trip) {
      // Old vehicle pulls away, then the new one rolls in and settles on its brakes.
      const t = Math.min(1, Math.max(0, time - trip.start) / trip.duration)
      if (trip.out) drive(trip.car, LANE * t * t)
      else {
        const u = 1 - t
        drive(trip.car, -LANE * u * u * u, t > .55 ? -.012 * Math.sin((t - .55) / .45 * Math.PI) : 0)
      }
      if (t === 1) { const end = trip.end; trip = null; end() }
    }
    const goal = open ? 1 : 0
    if (progress !== goal) {
      // Advance by elapsed time, so slow devices open the doors at the same speed.
      const elapsed = Math.max(0, time - doorClock)
      doorClock = time
      progress = reduceMotion.matches ? goal : THREE.MathUtils.clamp(progress + (open ? 1 : -1) * elapsed / 900, 0, 1)
      if (current) setDoors(current, progress)
    }
    if (bounce) playBounce(time)
    const lidGoal = lidsOpen ? 1 : 0
    if (lidProgress !== lidGoal) {
      const elapsed = Math.max(0, time - lidClock)
      lidClock = time
      lidProgress = reduceMotion.matches ? lidGoal : THREE.MathUtils.clamp(lidProgress + (lidsOpen ? 1 : -1) * elapsed / 1100, 0, 1)
      if (current) setLids(current, lidProgress)
    }
    controls.update(dt)
    aimGlow()
    renderer.render(scene, camera)
    if (transition || trip || paintFade || night !== nightGoal || controls.autoRotate || progress !== goal || lidProgress !== lidGoal || bounce) invalidate()
  }

  function spin(on) {
    controls.autoRotate = on
    $('#spin').setAttribute('aria-pressed', String(on))
    if (on) { transition = null; select('[data-view]', null) }
    invalidate()
  }
  function view(btn) {
    spin(false)
    select('[data-view]', btn)
    const [a, e] = VIEWS[btn.dataset.view].map(rad)
    const az = controls.getAzimuthalAngle(), el = Math.PI / 2 - controls.getPolarAngle()
    const daz = Math.atan2(Math.sin(a - az), Math.cos(a - az))
    zoomed = false
    if (reduceMotion.matches) { transition = null; place(a, e, base) }
    else transition = {az, daz, el, del: e - el, r0: controls.getDistance(), r1: base, start: performance.now(), duration: 450 + Math.abs(daz) * 150}
    invalidate()
  }
  function zoom(factor) {
    transition = null
    zoomed = true
    const d = THREE.MathUtils.clamp(controls.getDistance() * factor, controls.minDistance, controls.maxDistance)
    camera.position.sub(TARGET).setLength(d).add(TARGET)
    controls.update()
    invalidate()
  }
  // A drag that moves the camera leaves the preset; a tap does not.
  let dragging = false
  controls.addEventListener('start', () => { dragging = true; transition = null })
  controls.addEventListener('end', () => { dragging = false })
  controls.addEventListener('change', () => {
    if (dragging) { if (controls.autoRotate) spin(false); select('[data-view]', null); zoomed = true }
    invalidate()
  })
  $('#spin').addEventListener('click', () => spin(!controls.autoRotate))
  $('#doors').addEventListener('click', () => {
    if (!current) return
    open = !open
    doorClock = performance.now()
    $('#doors').setAttribute('aria-pressed', String(open))
    invalidate()
  })
  $('#lids').addEventListener('click', () => {
    if (!current) return
    if (car().kind === 'bike') { if (!trip) startBounce(current); return }
    lidsOpen = !lidsOpen
    lidClock = performance.now()
    $('#lids').setAttribute('aria-pressed', String(lidsOpen))
    invalidate()
  })
  $('#night').addEventListener('click', () => {
    nightGoal = nightGoal ? 0 : 1
    $('#night').setAttribute('aria-pressed', String(!!nightGoal))
    document.body.classList.toggle('night', !!nightGoal)
    if (!nightGoal) drivers.high = false
    showSignals()
    setLamps()
    invalidate()
  })
  $('#zoom-in').addEventListener('click', () => zoom(.84))
  $('#zoom-out').addEventListener('click', () => zoom(1 / .84))
  $('#reset').addEventListener('click', () => view($('[data-view="front"]')))
  for (const b of $$('[data-view]')) b.addEventListener('click', () => view(b))

  // Metal flake in a modern paint: full for colours and silver, almost none for white, which it would turn grey.
  function flake(m) {
    if (!m.userData.flake) return
    const {r, g, b} = m.color
    m.metalness = .55 - .5 * THREE.MathUtils.smoothstep(.21 * r + .72 * g + .07 * b, .45, .7)
  }
  // The swatches belong to the shown car; each car remembers its last paint.
  const chosen = {}
  function showPaints() {
    const id = carId
    $('#paints').replaceChildren()
    CARS[id].paints.forEach(([label, swatch, colour, roof, plate], i) => {
      const b = document.createElement('button')
      b.type = 'button'
      b.setAttribute('aria-label', label)
      b.title = label
      b.style.setProperty('--swatch', swatch)
      b.addEventListener('click', () => {
        select('#paints button', b)
        $('#paint-name').textContent = label
        chosen[id] = i
        const list = [[current.paint, colour], [current.roof, roof ?? colour], [current.plate, plate]].filter(([m, c]) => m && c)
          .map(([m, c]) => [m, m.color.clone(), new THREE.Color(c)])
        const sudden = reduceMotion.matches || !b.dataset.used
        for (const [m, , to] of list) if (sudden) { m.color.copy(to); flake(m) }
        paintFade = sudden ? null : {list, start: performance.now()}
        invalidate()
      })
      $('#paints').append(b)
    })
    $$('#paints button')[chosen[id] ?? 0].click()
    for (const b of $$('#paints button')) b.dataset.used = 1
  }

  // Show a car: the loader covers the stage on its first load, then the scene swaps model, shadow and paints.
  let pending = null, leaving = null, shown = null
  // The bounce plays the clip in the file. Its wheels rise under a still body, so the whole vehicle is then set back down on them.
  let bounce = null
  function endBounce() {
    if (!bounce) return
    bounce.mixer.stopAllAction()
    bounce.car.model.position.y = 0
    bounce.car.model.rotation.z = 0
    bounce = null
  }
  function startBounce(c) {
    endBounce()
    const clip = c.clips.find(k => k.name === 'Suspension_Bounce')
    if (!clip) return
    const ends = [c.wheels[0], c.wheels.at(-1)].map(node => { c.model.updateMatrixWorld(true); return {node, at: node.getWorldPosition(new THREE.Vector3()).applyMatrix4(c.model.matrixWorld.clone().invert())} })
    const mixer = new THREE.AnimationMixer(c.model)
    mixer.clipAction(clip).setLoop(THREE.LoopOnce).play()
    bounce = {car: c, mixer, ends, start: performance.now(), length: clip.duration}
    invalidate()
  }
  function playBounce(time) {
    const {car: c, mixer, ends, start, length} = bounce, t = Math.max(0, time - start) / 1000
    if (t >= length) { endBounce(); return }
    mixer.setTime(t)
    c.model.updateMatrixWorld(true)
    const back = c.model.matrixWorld.clone().invert()
    const [f, r] = ends.map(e => e.node.getWorldPosition(new THREE.Vector3()).applyMatrix4(back).y - e.at.y)
    const lean = (r - f) / (ends[0].at.x - ends[1].at.x)
    c.model.rotation.z = lean
    c.model.position.y = -f - lean * ends[0].at.x
  }
  const roll = (v, out) => new Promise(end => {
    trip = {car: v, out, start: performance.now(), duration: out ? 620 : 1250, end}
    invalidate()
  })
  async function show(id) {
    const ticket = pending = {}
    const ready = load(id)
    ready.catch(() => {})
    document.body.classList.add('swap')
    endBounce()
    if (current && !leaving) {
      // Finish any roll-in first, then drive away. A second click while leaving joins the same exit.
      if (trip) { const {car: c, end} = trip; trip = null; drive(c, 0); end() }
      const going = current
      leaving = (reduceMotion.matches || document.hidden ? Promise.resolve() : roll(going, true)).then(() => {
        scene.remove(going.rig)
        drive(going, 0)
        current = null
        leaving = null
        invalidate()
      })
    }
    let arrived = false
    ready.then(() => { arrived = true }, () => {})
    await (leaving ?? Promise.resolve())
    if (ticket !== pending) return
    if (!arrived) {
      announced = -1
      $('#load-bar').style.width = '0%'
      $('#load-text').textContent = `Loading the ${CARS[id].name}`
      $('#loading').hidden = false
      document.body.classList.remove('ready')
    }
    let next
    try { next = await ready } catch (e) {
      if (ticket !== pending) return
      if (!shown || shown === id) { stageOf = e.stageOf ?? 'scene'; throw e }
      // Go back to the vehicle that was here, and say so.
      console.error(e)
      toast(`The ${CARS[id].name} could not load. Check your connection and try again.`)
      switchTo(shown)
      return
    }
    if (ticket !== pending) return
    current = next
    shown = id
    remember(id)
    next.rig.add(ground)
    ground.material.uniforms.map.value = next.shadowTex
    scene.add(next.rig)
    setRoom(!!CARS[id].modern)
    progress = open ? 1 : 0
    setDoors(next, progress)
    lidProgress = lidsOpen ? 1 : 0
    setLids(next, lidProgress)
    showLids(next)
    setNight(night)
    showPaints()
    resize()
    $('#loading').hidden = true
    document.body.classList.add('ready')
    document.body.classList.remove('swap')
    $('#load-status').textContent = `${CARS[id].full} ready`
    if (reduceMotion.matches || document.hidden) { drive(next, 0); invalidate() }
    else { drive(next, -LANE); await roll(next, false) }
  }
  onStage = () => { endBounce(); return onStageNow() }
  const onStageNow = () => current && shown === carId ? current : null
  onSwitch = id => { show(id).catch(fallback) }

  if (!document.fullscreenEnabled) $('#full').hidden = true
  $('#full').addEventListener('click', async () => {
    try {
      if (document.fullscreenElement) await document.exitFullscreen()
      else await document.documentElement.requestFullscreen()
    } catch { $('#full').hidden = true }
  })
  document.addEventListener('fullscreenchange', () => {
    const full = !!document.fullscreenElement
    $('#full').title = full ? 'Exit fullscreen' : 'Fullscreen'
    $('#full').setAttribute('aria-label', $('#full').title)
  })
  addEventListener('keydown', e => {
    if (busy() || e.metaKey || e.ctrlKey || e.altKey || e.target.closest?.('[role=tab]')) return
    const turn = (fn, a) => { spin(false); transition = null; select('[data-view]', null); fn.call(controls, a); invalidate() }
    switch (e.key) {
      case '+': case '=': zoom(.84); break
      case '-': case '_': zoom(1 / .84); break
      case 'Home': view($('[data-view="front"]')); break
      case 'ArrowLeft': turn(controls.rotateLeft, .14); break
      case 'ArrowRight': turn(controls.rotateLeft, -.14); break
      case 'ArrowUp': turn(controls.rotateUp, .1); break
      case 'ArrowDown': turn(controls.rotateUp, -.1); break
      default: return
    }
    e.preventDefault()
  })

  // A lost context is usually restored by the browser, for example after a phone backgrounds the tab.
  // While the page is hidden that can take any length of time, so only count time in view.
  let restoreTimer = 0, lost = false
  const waitForRestore = () => {
    clearTimeout(restoreTimer)
    if (lost && !document.hidden) restoreTimer = setTimeout(() => { stageOf = 'lost'; fallback('context lost') }, 8000)
  }
  canvas.addEventListener('webglcontextlost', () => { lost = true; waitForRestore() })
  document.addEventListener('visibilitychange', waitForRestore)
  canvas.addEventListener('webglcontextrestored', () => {
    lost = false
    clearTimeout(restoreTimer)
    rooms = {}
    setRoom(!!CARS[shown]?.modern)
    invalidate()
  })
  get.addEventListener('close', invalidate)
  notes.addEventListener('close', invalidate)
  document.addEventListener('visibilitychange', invalidate)
  new ResizeObserver(resize).observe(canvas)
  place(...VIEWS.front.map(rad), base)
  controls.update()
  await show(carId)
  controls.update()
  renderer.render(scene, camera)
}

start().catch(fallback)
}
