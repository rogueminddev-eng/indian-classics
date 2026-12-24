// Drive the viewer in Chromium: load, paint, doors, views, notes, phone layout.
// node tools/check.cjs [outDir] [look|phone|save]   (serves viewer/ itself; three.js comes from node_modules)
const {chromium} = require('playwright')
const http = require('node:http')
const fs = require('node:fs')
const path = require('node:path')

const root = path.join(__dirname, '..')
const viewer = path.join(root, 'site')
const part = process.argv[3] || 'look'
const out = process.argv[2] || path.join(root, 'out', 'check')
fs.mkdirSync(out, {recursive: true})
const types = {'.html': 'text/html', '.js': 'text/javascript', '.json': 'application/json', '.zip': 'application/zip', '.png': 'image/png', '.jpg': 'image/jpeg', '.glb': 'model/gltf-binary'}

const server = http.createServer((req, res) => {
  const file = path.join(viewer, decodeURIComponent(new URL(req.url, 'http://x').pathname).replace(/\/$/, '/index.html'))
  if (!file.startsWith(viewer) || !fs.existsSync(file)) { res.writeHead(404); return res.end() }
  res.writeHead(200, {'content-type': types[path.extname(file)] || 'application/octet-stream', 'content-length': fs.statSync(file).size})
  fs.createReadStream(file).pipe(res)
})

;(async () => {
  await new Promise(r => server.listen(0, '127.0.0.1', r))
  const base = `http://127.0.0.1:${server.address().port}/`
  const browser = await chromium.launch({args: ['--enable-unsafe-swiftshader', '--use-angle=swiftshader']})
  const errors = []
  const page = await browser.newPage({viewport: {width: 1320, height: 840}, deviceScaleFactor: 1})
  page.on('pageerror', e => errors.push(String(e)))
  page.on('console', m => { if (m.type() === 'error') errors.push(m.text()) })
  await page.route('https://fonts.googleapis.com/**', r => r.fulfill({body: '', contentType: 'text/css'}))
  await page.route('https://fonts.gstatic.com/**', r => r.abort())
  // The big archives live on the downloads branch; tests use the copies in out/files.
  const archives = c => c.route('https://raw.githubusercontent.com/**', r => r.fulfill({path: path.join(root, 'out/files', path.basename(new URL(r.request().url()).pathname)), headers: {'access-control-allow-origin': '*'}}))
  await archives(page)
  const btn = (name, exact = true) => page.getByRole('button', {name, exact})
  const tab = name => page.getByRole('tab', {name, exact: true})
  const shot = n => page.screenshot({path: path.join(out, n + '.png')})
  const ready = async (id, wait = 2500) => { await page.waitForFunction(i => document.body.classList.contains('ready') && !document.body.classList.contains('swap') && document.querySelector('[aria-selected=true]').dataset.car === i, id, {timeout: 90000}); await page.waitForTimeout(wait) }
  const text = s => page.textContent(s)
  if (part === 'look') {
    await page.goto(base); await ready('ambassador'); await shot('desktop')
    await btn('Doors').click(); await btn('Lights').click(); await page.waitForTimeout(3500); await shot('night')
    await btn('Side').click(); await page.waitForTimeout(3000); await shot('night-side')
    await btn('Rear ¾').click(); await page.waitForTimeout(3000); await shot('night-rear')
    // Lamps: one signal at a time, high beam needs the lights, and lights off puts high beam out.
    const pressed = () => page.evaluate(() => [...document.querySelectorAll('[data-lamp][aria-pressed=true]')].map(b => b.dataset.lamp).join('+') || 'none')
    await btn('Left indicator').click(); await btn('Brake lights').click(); await shot('left-brake'); console.log('lamps on:', await pressed())
    await btn('Hazard lights').click(); await btn('High beam').click(); console.log('lamps on:', await pressed())
    await btn('Hazard lights').click(); await btn('Brake lights').click(); await btn('Lights').click(); console.log('after lights off:', await pressed()); await btn('Lights').click(); await page.waitForTimeout(1500)
    await btn('Lights').click(); await btn('Doors').click(); await btn('Kolkata taxi yellow').click(); await page.waitForTimeout(2500); await shot('yellow-rear')
    await btn('Front ¾').click(); await page.waitForTimeout(2500)
    await tab('Padmini').click(); await page.waitForTimeout(350); await shot('leaving'); await ready('padmini'); await shot('padmini')
    await tab('Maruti 800').click(); await page.waitForTimeout(100); await tab('Nano').click(); await ready('nano'); await shot('nano')
    console.log('quick double switch lands on:', await text('h1'), await page.evaluate(() => location.hash))
    await tab('Nano').focus(); await page.keyboard.press('ArrowLeft'); await ready('maruti'); await shot('maruti')
    await btn('Top').click(); await page.waitForTimeout(2500); await page.mouse.click(660, 300)
    console.log('top kept after tap:', await btn('Top').getAttribute('aria-pressed')); await shot('top')
    await btn('Build notes').click(); await page.waitForFunction(() => document.querySelector('#shot').naturalWidth > 0 && document.querySelector('#bars').textContent.includes('3.35')); await shot('notes')
    await page.keyboard.press('Escape')
    // A model that cannot load must put the previous vehicle back.
    await page.route('**/*.glb', r => r.abort()); await tab('Ambassador').click(); await page.waitForTimeout(3500)
    console.log('cached vehicle still opens offline:', await text('h1'))
    await page.evaluate(() => { const gl = document.querySelector('#view').getContext('webgl2'); window.__x = gl.getExtension('WEBGL_lose_context'); __x.loseContext() })
    await page.waitForTimeout(400); await page.evaluate(() => __x.restoreContext()); await page.waitForTimeout(1500)
    console.log('after context restore, fallback visible:', await page.isVisible('#fallback'))
  } else if (part === 'phone') {
    await page.setViewportSize({width: 390, height: 844}); await page.goto(base + '#nano'); await ready('nano')
    for (const [w, h, n] of [[390, 844, 'phone'], [360, 640, 'phone-small'], [844, 390, 'phone-landscape'], [720, 800, 'pane']]) {
      await page.setViewportSize({width: w, height: h}); await page.waitForTimeout(1200); await shot(n)
      console.log(n, 'overflow:', await page.evaluate(() => document.documentElement.scrollWidth > innerWidth || document.documentElement.scrollHeight > innerHeight))
    }
    await page.setViewportSize({width: 390, height: 844}); await btn('Download model').click(); await page.waitForTimeout(500); await shot('phone-get'); await page.keyboard.press('Escape')
    await page.route('**/*.glb', r => r.abort()); await tab('Padmini').click(); await page.waitForSelector('#toast:not([hidden])'); await ready('nano')
    console.log('failed load returns to:', await text('h1'), '|', await text('#toast'))
    await page.emulateMedia({colorScheme: 'dark', reducedMotion: 'reduce'}); await page.setViewportSize({width: 1320, height: 840}); await page.waitForTimeout(1200); await shot('dark')
  } else if (part === 'touch') {
    // Every vehicle is opened on both kinds of phone, then every button is pressed on the last one (a bike).
    // Real phone emulation: touch pointer, mobile viewport and browser identity. Every vehicle, every button.
    const {devices} = require('playwright')
    for (const name of (process.argv[4] || 'Pixel 7,iPhone 14').split(',')) {
      const ctx = await browser.newContext({...devices[name], deviceScaleFactor: 1}), p = await ctx.newPage(), bad = []
      await archives(p)
      p.on('pageerror', e => bad.push(String(e)))
      await p.goto(base)
      const up = id => p.waitForFunction(i => document.querySelector('#fallback:not([hidden])') || (document.body.classList.contains('ready') && !document.body.classList.contains('swap') && document.querySelector('[aria-selected=true]').dataset.car === i), id, {timeout: 60000})
      for (const kind of ['car', 'bike']) {
        if (kind === 'bike') { await p.tap('#kinds [data-kind=bike]'); await p.waitForSelector('#tab-bullet') }
        for (const id of await p.evaluate(() => [...document.querySelectorAll('[data-car]')].map(b => b.dataset.car))) {
          await p.tap('#tab-' + id); await up(id)
          console.log(name, id, 'coarse:', await p.evaluate(() => matchMedia('(pointer: coarse)').matches), 'fallback:', await p.isVisible('#fallback'), await p.textContent('#why'))
        }
      }
      await p.tap('#kinds [data-kind=car]'); await p.waitForSelector('#tab-padmini'); await p.tap('#tab-padmini'); await up('padmini'); await p.tap('#lids'); await p.waitForTimeout(1500); await p.screenshot({path: path.join(out, name.replace(' ', '-') + '-lids.png')})
      console.log(name, 'lids open:', await p.getAttribute('#lids', 'aria-pressed')); await p.tap('#lids'); await p.tap('#kinds [data-kind=bike]'); await p.waitForSelector('#tab-ronin'); await p.tap('#tab-ronin'); await up('ronin')
      for (const s of ['#doors', '#night', '#spin', '[data-view=side]', '#zoom-in', '#reset', '#lids', '[data-lamp=left]', '[data-lamp=hazard]', '[data-lamp=right]', '[data-lamp=brake]', '[data-lamp=high]']) await p.tap(s)
      await p.tap('#paints button:nth-child(3)'); await p.waitForTimeout(1500)
      await p.screenshot({path: path.join(out, name.replace(' ', '-') + '.png')})
      await p.tap('#open-get'); await p.waitForTimeout(300)
      console.log(name, 'downloads:', await p.locator('#formats strong').allTextContents())
      const [d] = await Promise.all([p.waitForEvent('download', {timeout: 60000}), p.tap('#formats li:first-child button')])
      console.log(name, 'saved', d.suggestedFilename(), 'errors:', JSON.stringify(bad))
      await ctx.close()
    }
  } else if (part === 'fallback') {
    const why = async n => { await page.waitForSelector('#fallback:not([hidden])', {timeout: 30000}); console.log(n, '->', await text('#why')) }
    await page.route('**/three.module.js', r => r.abort()); await page.goto(base + '#nano'); await why('library blocked')
    await btn('Download model').click(); await page.waitForTimeout(400)
    console.log('downloads offered:', await page.locator('#formats strong').allTextContents(), '|', await text('#get-status'))
    await page.unroute('**/three.module.js'); await page.route('**/*.glb', r => r.abort()); await page.goto(base + '?2#nano'); await why('model blocked'); await shot('fallback')
    await page.unroute('**/*.glb'); await page.goto(base + '?3#nano'); await ready('nano')
    await page.evaluate(() => { document.querySelector('#view').getContext('webgl2').getExtension('WEBGL_lose_context').loseContext() }); await why('context lost')
    await page.addInitScript(() => { const g = HTMLCanvasElement.prototype.getContext; HTMLCanvasElement.prototype.getContext = function (t, ...a) { return t === 'webgl2' ? null : g.call(this, t, ...a) } })
    await page.goto(base + '?4#nano'); await why('webgl off')
  } else {
    await page.goto(base + '#maruti'); await ready('maruti'); await btn('Bright red').click(); await btn('Doors').click(); await page.waitForTimeout(1500)
    for (const f of ['GLB', 'Game', 'OBJ', 'STL', 'FBX', 'Blender']) {
      await btn('Download model').click(); if (f === 'GLB') { await page.waitForTimeout(400); await shot('get') }
      const b = btn('Download ' + f); if (!await b.count()) { console.log(f, 'not offered'); await page.keyboard.press('Escape'); continue }
      const [d] = await Promise.all([page.waitForEvent('download', {timeout: 60000}), b.click()]); await d.saveAs(path.join(out, d.suggestedFilename())); await page.waitForFunction(() => document.querySelector('#get-status').textContent, null, {timeout: 60000})
      console.log(f, await text('#get-status')); await page.keyboard.press('Escape')
    }
  }
  console.log(part, 'errors:', JSON.stringify(errors.filter(e => !/404|ERR_FAILED/.test(e))))
  await browser.close()
  server.close()
})().catch(e => { console.error(e); server.close(); process.exit(1) })
