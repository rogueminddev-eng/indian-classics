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
    const THREE = await import('three'), {GLTFLoader} = await import('three/addons/loaders/GLTFLoader.js'), {RoomEnvironment} = await import('three/addons/environments/RoomEnvironment.js')
    const {VEHICLES} = await import('/vehicles.js'), canvas = document.querySelector('canvas')
    const g = new THREE.WebGLRenderer({canvas, alpha: true, antialias: true, preserveDrawingBuffer: true})
    g.setSize(396, 156, false); g.toneMapping = THREE.NeutralToneMapping
    const env = new THREE.PMREMGenerator(g).fromScene(new RoomEnvironment(), .03).texture, out = {}
    for (const [id, v] of Object.entries(VEHICLES)) {
      if (only.length && !only.includes(id)) continue
      const s = new THREE.Scene(); s.environment = env
      const m = (await new GLTFLoader().loadAsync('/' + v.file)).scene
      m.traverse(o => { if (!o.isMesh) return; const n = o.material.name
        if (/ roof paint$/.test(n)) o.material.color.set(v.paints[0][3] ?? v.paints[0][2]); else if (/ paint$/.test(n)) o.material.color.set(v.paints[0][2])
        if (n === 'Glass') { Object.assign(o.material, {transmission: 0, transparent: true, opacity: .5}); o.material.color.set('#3f4b49') } })
      s.add(m)
      const w = v.kind === 'bike' ? 2.35 : 4.8, h = w * 156 / 396, box = new THREE.Box3().setFromObject(m), mid = (box.min.x + box.max.x) / 2
      const cam = new THREE.OrthographicCamera(-w / 2, w / 2, h - .02, -.02, .1, 30); cam.position.set(mid, 0, 10)
      g.render(s, cam); out[id] = canvas.toDataURL('image/png')
    }
    return out
  }, process.argv.slice(2))
  for (const [id, d] of Object.entries(got)) { const f = Buffer.from(d.split(',')[1], 'base64'); fs.writeFileSync(path.join(viewer, `thumb-${id}.png`), f); console.log(id, f.length) }
  await b.close(); server.close()
})()
