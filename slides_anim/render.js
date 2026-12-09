// Render a clip of index.html to MP4, frame by frame, on the CPU (SwiftShader), frames piped into ffmpeg.
//
//   source /home/minura/Himeth/anim_tools/env_anim.sh
//   node slides_anim/render.js --clip overview --out slides_anim/out/01_overview.mp4
//   node slides_anim/render.js --clip overview --stills 0,5,10 --outdir <dir>     (PNG checks, no video)
// Options: --w 1920 --h 1080 --fps 30 --crf 18
const http = require('http');
const fs = require('fs');
const path = require('path');
const { spawn } = require('child_process');
const { chromium } = require('playwright-core');

const args = Object.fromEntries(process.argv.slice(2).reduce((a, v, i, all) =>
  (v.startsWith('--') ? a.concat([[v.slice(2), all[i + 1]]]) : a), []));
const ROOT = __dirname;
const clip = args.clip || 'overview';
const W = +(args.w || 1920), H = +(args.h || 1080), FPS = +(args.fps || 30), CRF = args.crf || '18';
const FFMPEG = process.env.FFMPEG;

const TYPES = { '.html': 'text/html', '.js': 'text/javascript', '.json': 'application/json', '.png': 'image/png',
  '.jpg': 'image/jpeg', '.woff2': 'font/woff2' };
function serve() {
  // static files of slides_anim only, on 127.0.0.1
  const server = http.createServer((req, res) => {
    const rel = decodeURIComponent(new URL(req.url, 'http://x').pathname).replace(/^\/+/, '');
    const file = path.resolve(ROOT, rel || 'index.html');
    if (!file.startsWith(ROOT + path.sep) || !fs.existsSync(file) || fs.statSync(file).isDirectory()) {
      res.writeHead(404); res.end(); return;
    }
    res.writeHead(200, { 'Content-Type': TYPES[path.extname(file)] || 'application/octet-stream' });
    fs.createReadStream(file).pipe(res);
  });
  return new Promise(r => server.listen(0, '127.0.0.1', () => r(server)));
}

(async () => {
  const server = await serve();
  const port = server.address().port;
  const browser = await chromium.launch({
    args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist', '--disable-gpu-sandbox'],
  });
  const page = await browser.newPage({ viewport: { width: W, height: H }, deviceScaleFactor: 1 });
  page.on('console', m => { if (m.type() === 'error' || m.type() === 'warning') console.log('[page]', m.text()); });
  page.on('pageerror', e => console.log('[page error]', e.message));
  await page.goto(`http://127.0.0.1:${port}/index.html?clip=${clip}&render=1&w=${W}&h=${H}&fps=${FPS}`
    + (args.title === '0' ? '&title=0' : ''));
  await page.waitForFunction(() => window.__ready === true, null, { timeout: 60000 });
  const dur = await page.evaluate(() => window.__duration);
  const shot = () => page.screenshot({ type: 'png', clip: { x: 0, y: 0, width: W, height: H } });

  if (args.stills) {
    const dir = args.outdir || '.';
    fs.mkdirSync(dir, { recursive: true });
    for (const s of args.stills.split(',')) {
      await page.evaluate(t => window.__setTime(t), +s);
      fs.writeFileSync(path.join(dir, `${clip}_t${(+s).toFixed(1)}.png`), await shot());
    }
    console.log('stills written to', dir);
  } else {
    const out = args.out || path.join(ROOT, 'out', `${clip}.mp4`);
    fs.mkdirSync(path.dirname(out), { recursive: true });
    const ff = spawn(FFMPEG, ['-y', '-loglevel', 'error', '-f', 'image2pipe', '-framerate', String(FPS), '-c:v', 'png', '-i', '-',
      '-c:v', 'libx264', '-preset', 'slow', '-crf', String(CRF), '-pix_fmt', 'yuv420p', '-movflags', '+faststart', out],
    { stdio: ['pipe', 'inherit', 'inherit'] });
    const n = Math.round(dur * FPS);
    const t0 = Date.now();
    for (let f = 0; f < n; f++) {
      await page.evaluate(t => window.__setTime(t), f / FPS);
      const buf = await shot();
      if (!ff.stdin.write(buf)) await new Promise(r => ff.stdin.once('drain', r));
      if (f % 60 === 0) console.log(`${clip}: frame ${f}/${n}  ${((Date.now() - t0) / 1000).toFixed(0)} s`);
    }
    ff.stdin.end();
    await new Promise(r => ff.on('close', r));
    console.log(`${clip}: wrote ${out} (${n} frames, ${dur} s) in ${((Date.now() - t0) / 1000).toFixed(0)} s`);
  }
  await browser.close();
  server.close();
})().catch(e => { console.error(e); process.exit(1); });
