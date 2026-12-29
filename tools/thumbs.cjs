// Draw the garage-strip side views from the web models, all at one scale. node tools/thumbs.cjs [id...]
const {chromium} = require('playwright'), http = require('node:http'), fs = require('node:fs'), path = require('node:path')
const root = path.join(__dirname, '..'), viewer = path.join(root, 'site')
const types = {'.html': 'text/html', '.js': 'text/javascript', '.glb': 'model/gltf-binary'}
const server = http.createServer((q, r) => {
  const p = decodeURIComponent(new URL(q.url, 'http://x').pathname)
  if (p === '/') { r.writeHead(200, {'content-type': 'text/html'}); return r.end('<script type="importmap">{"imports":{"three":"/three/three.module.js","three/addons/":"/three/addons/"}}</script><canvas></canvas>') }
  const f = path.join(viewer, p)
  if (!fs.existsSync(f)) { r.writeHead(404); return r.end() }
  r.writeHead(200, {'content-type': types[path.extname(f)] || 'application/octet-stream'}); fs.createReadStream(f).pipe(r)
})
;(async () => {
  await new Promise(r => server.listen(0, '127.0.0.1', r))
  const b = await chromium.launch({args: ['--enable-unsafe-swiftshader', '--use-angle=swiftshader']}), page = await b.newPage()
  page.on('pageerror', e => console.log(String(e)))
  await page.goto(`http://127.0.0.1:${server.address().port}/`)
  const got = await page.evaluate(async only => {
    const THREE = await import('three'), {GLTFLoader} = await import('three/addons/loaders/GLTFLoader.js')
    const {VEHICLES} = await import('/vehicles.js'), canvas = document.querySelector('canvas')
    // Drawn at four times the size and shrunk, so thin gaps and wheel spokes stay clean.
    const W = 396, H = 156, BIG = 4, small = document.createElement('canvas'), pen = small.getContext('2d')
    small.width = W; small.height = H; pen.imageSmoothingQuality = 'high'
    const g = new THREE.WebGLRenderer({canvas, alpha: true, antialias: true, preserveDrawingBuffer: true})
    g.setSize(W * BIG, H * BIG, false); g.toneMapping = THREE.NeutralToneMapping
    // The same room, paint and glass as site/app.js, so the picture matches the car above it.
    const studio = modern => {
      const W = 512, H = 256, data = new Uint16Array(W * H * 4), half = THREE.DataUtils.toHalfFloat, S = THREE.MathUtils.smoothstep
      for (let j = 0; j < H; j++) for (let i = 0; i < W; i++) {
        const el = ((j + .5) / H - .5) * Math.PI, az = ((i + .5) / W - .5) * 2 * Math.PI
        const x = Math.cos(el) * Math.cos(az), y = Math.sin(el), z = Math.cos(el) * Math.sin(az)
        let v = y < 0 ? (modern ? .10 + .22 * S(-y, .04, .55) : .30 - .10 * S(-y, 0, .5)) : (modern ? .20 : .16) + .16 * S(y, .02, .75)
        if (y > .05) v += 7 * (1 - S(Math.abs(x / y), .7, 2.4)) * (1 - S(Math.abs(z / y + .25), .15, .6))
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
    const pmrem = new THREE.PMREMGenerator(g), rooms = [false, true].map(m => pmrem.fromEquirectangular(studio(m)).texture), out = {}
    for (const [id, v] of Object.entries(VEHICLES)) {
      if (only.length && !only.includes(id)) continue
      const s = new THREE.Scene(); s.environment = rooms[+!!v.modern]
      const key = new THREE.DirectionalLight('#fff6ea', 1.1); key.position.set(2, 6, 3); s.add(key)
      const m = (await new GLTFLoader().loadAsync('/' + v.file)).scene
      const paint = (name, colour) => {
        const c = new THREE.Color(colour), light = .21 * c.r + .72 * c.g + .07 * c.b
        return new THREE.MeshPhysicalMaterial({name, color: c, clearcoat: 1, ...(v.modern
          ? {metalness: .55 - .5 * THREE.MathUtils.smoothstep(light, .45, .7), roughness: .38, specularIntensity: .6, clearcoatRoughness: .02}
          : {metalness: 0, roughness: .42, specularIntensity: .35, clearcoatRoughness: .04})})
      }
      m.traverse(o => { if (!o.isMesh) return; const n = o.material.name
        if (/ roof paint$/.test(n)) o.material = paint(n, v.paints[0][3] ?? v.paints[0][2]); else if (/ paint$/.test(n)) o.material = paint(n, v.paints[0][2])
        if (n === 'Glass') { Object.assign(o.material, {transmission: 0, transparent: true, opacity: v.modern ? .74 : .5, depthWrite: false}); o.material.color.set(v.modern ? '#0b0f10' : '#3f4b49') } })
      s.add(m)
      const w = v.kind === 'bike' ? 3.2 : 4.8, h = w * H / W, box = new THREE.Box3().setFromObject(m), mid = (box.min.x + box.max.x) / 2
      const cam = new THREE.OrthographicCamera(-w / 2, w / 2, h - .02, -.02, .1, 30); cam.position.set(mid, 0, 10)
      g.toneMappingExposure = v.modern || v.kind === 'bike' ? 1.15 : 1.5
      g.render(s, cam); pen.clearRect(0, 0, W, H); pen.drawImage(canvas, 0, 0, W, H); out[id] = small.toDataURL('image/png')
      m.traverse(o => { o.geometry?.dispose() })
    }
    return out
  }, process.argv.slice(2))
  for (const [id, d] of Object.entries(got)) { const f = Buffer.from(d.split(',')[1], 'base64'); fs.writeFileSync(path.join(viewer, `thumb-${id}.png`), f); console.log(id, f.length) }
  await b.close(); server.close()
})()
