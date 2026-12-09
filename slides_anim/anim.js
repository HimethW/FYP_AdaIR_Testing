// BandIR slide animations: three.js scenes, one per clip (?clip=overview|bandsplit|bsa|shapes|dcpt).
// Everything is a function of the clip time t, so render.js can step frame by frame (exact, no dropped frames).
//
// Where to tweak:
//   C        colours (one place)
//   TXT      every label on screen, per clip
//   CLIPS    clip list and lengths (seconds)
//   each clip's build function: positions, and an update(t) with the timing of every step (times in seconds)

import * as THREE from 'three';
import { CSS2DRenderer, CSS2DObject } from 'three/addons/CSS2DRenderer.js';
import { OrbitControls } from 'three/addons/OrbitControls.js';

// ------------------------------------------------------------------ colours
const C = {
  bg: '#0b0f17',
  grid: '#33506f',
  block: '#d9a5c9',      // BandIR backbone (pink = teacher, as in the student video)
  blockRef: '#c993bb',   // refinement blocks
  conv: '#efe3bb',       // plain convolutions
  feat: '#a7c8e6',       // feature maps P / X
  bandCore: '#dce8ff',   // core of a band block
  dot: '#4086ff', star: '#ff8020', lobe: '#28c864', rest: '#bec4cc',
  sgb: '#f2c14e',        // shape generator (new)
  bsa: '#b79cff',        // band self-attention (new)
  ca: '#e9eef5',         // cross-attention boxes
  cls: '#8f86b8',        // DCPT classifier
  flowA: '#f6e7a6', flowB: '#9fe8ff',
  arc: '#7d8ca4',
  text: '#e9eef5', teacher: '#ecaed6', out: '#93e6b4', note: '#f3e3a1', dim: '#8d9bb0', warn: '#ff8f8f',
};
const BANDS = ['dot', 'star', 'lobe', 'rest'];
const sw = (...cols) => cols.map(c => `<i class="sw" style="background:${c}"></i>`).join('');
const SW4 = () => sw(C.dot, C.star, C.lobe, C.rest);

// ------------------------------------------------------------------ text
const TXT = {
  overview: {
    pill: 'Input: Haze + rain (CDD-11)', title: 'BandIR teacher · 31.1M params',
    input: 'Input · degraded image',
    enc: 'Encoder · 4, 6, 6 Transformer blocks',
    latent: 'Latent · 8 blocks · 1/8 res',
    dec: 'Decoder · 6, 6, 4 blocks + 4 refine',
    band: () => SW4() + 'Band blocks (AFLB*) ×3 · 4 shaped bands',
    feed: 'the degraded image goes into every band block',
    out: 'Output · restored',
    res: '+ input (residual)',
  },
  bandsplit: {
    pill: 'Input: Haze + rain (CDD-11)', title: 'Inside a band block (AFLB*)',
    input: 'I · degraded image', conv: 'Conv 3×3', P: 'P · features',
    fft: 'FFT · spectrum', fftNote: 'centre = smooth parts, edge = fine detail',
    sgb: 'SGB · mean & std of P → 8 shape numbers',
    masks: () => SW4() + 'dot · star · lobe · rest',
    split: 'spectrum × each mask',
    ifft: 'IFFT → 4 band maps',
    names: ['dot', 'star', 'lobe', 'rest'],
    desc: ['smooth colours · lowest frequencies', 'horizontal & vertical edges', 'fine left-right detail · rain streaks',
      'everything else · texture, noise'],
    sum: 'the 4 masks add up to 1 → nothing is lost',
  },
  bsa: {
    pill: 'Input: Haze + rain (CDD-11)', title: 'Mixing the bands: CA + BSA',
    X: 'X · decoder features',
    ca: 'cross-attention ×4 · q = band, k/v = X',
    bsa: 'BSA · per pixel, 4×4 attention over the bands',
    probe: 'one pixel',
    sum: 'Σ', conv: 'Conv 1×1 → X_m', ca2: 'CA · q = X, k/v = X_m',
    alpha: 'α · CA + X', alpha2: 'α = 0 at start → identity',
    out: 'back to the decoder',
  },
  shapes: {
    title: 'SGB adapts the bands to each image',
    sgb: 'SGB', spec: 'block 2 · learned band shapes',
    note: 'trained BandIR · mean shapes over 20 test images per type',
    area: 'share of the spectrum',
    states: [
      { key: 'start', pill: 'Before training (starting shapes)', dot: '#8d9bb0', img: 'img_clean.jpg', spec: 'spec_clean.png' },
      { key: 'noise s50', pill: 'Input: Noise σ50', dot: '#b9a6ff', img: 'img_noise50_in.jpg', spec: 'spec_noise50.png' },
      { key: 'rain', pill: 'Input: Rain', dot: '#7fc8ff', img: 'img_rain_in.jpg', spec: 'spec_rain.png' },
      { key: 'haze', pill: 'Input: Haze', dot: '#f0c674', img: 'img_haze_in.jpg', spec: 'spec_haze.png' },
      { key: 'haze+rain (CDD-11)', pill: 'Input: Haze + rain (CDD-11)', dot: '#9fe8ff', img: 'img_hazerain_in.jpg', spec: 'spec_hazerain.png' },
    ],
  },
  dcpt: {
    pill: 'Input: Haze + rain (CDD-11)',
    title1: 'Stage 1 · DCPT: learn to recognise the degradation',
    title2: 'Stage 2 · fine-tune for restoration',
    input: 'degraded input', taps: 'decoder features (3 levels)',
    cls: 'classifier · 7.45M · pre-training only',
    classes: 'CDD-11 · 11 degradation classes',
    win: 7, winText: 'haze + rain ✓',
    acc: '88% held-out accuracy after DCPT',
    bands: 'the class loss also trains the band blocks',
    dropped: 'classifier dropped',
    init: 'start from the DCPT weights',
    out: 'restored output',
  },
};

// ------------------------------------------------------------------ clips (length in seconds)
const CLIPS = {
  overview: { dur: 15, build: clipOverview },
  bandsplit: { dur: 15, build: clipBandSplit },
  bsa: { dur: 14, build: clipBSA },
  shapes: { dur: 12.5, build: clipShapes },
  dcpt: { dur: 14, build: clipDCPT },
};

// ================================================================== engine
const Q = new URLSearchParams(location.search);
const RENDER = Q.get('render') === '1';
const W = +(Q.get('w') || 1920), H = +(Q.get('h') || 1080);
const CLIP = CLIPS[Q.get('clip')] ? Q.get('clip') : 'overview';
const stage = document.getElementById('stage');
stage.style.width = W + 'px'; stage.style.height = H + 'px';
document.documentElement.style.setProperty('--u', (H / 1080) + 'px');
if (Q.get('title') === '0') document.getElementById('ttl').style.display = 'none';

const renderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true });
renderer.setPixelRatio(1);
renderer.setSize(W, H);
renderer.outputColorSpace = THREE.SRGBColorSpace;
stage.prepend(renderer.domElement);
const labelRenderer = new CSS2DRenderer();
labelRenderer.setSize(W, H);
labelRenderer.domElement.id = 'labels';
renderer.domElement.after(labelRenderer.domElement);

const scene = new THREE.Scene();
scene.background = new THREE.Color(C.bg);
scene.fog = new THREE.Fog(C.bg, 17, 50);
const camera = new THREE.PerspectiveCamera(36, W / H, 0.1, 300);
scene.add(new THREE.HemisphereLight(0xcfe0ff, 0x0d1420, 1.25));
const sun = new THREE.DirectionalLight(0xffffff, 1.5);
sun.position.set(6, 12, 9);
scene.add(sun);
scene.add(new THREE.AmbientLight(0xffffff, 0.3));

const V = (x, y, z = 0) => new THREE.Vector3(x, y, z);
const WHITE = new THREE.Color('#ffffff');
const clamp = (x, a = 0, b = 1) => Math.min(b, Math.max(a, x));
const ease = x => { x = clamp(x); return x < 0.5 ? 4 * x * x * x : 1 - Math.pow(-2 * x + 2, 3) / 2; };
const easeOut = x => 1 - Math.pow(1 - clamp(x), 3);
const ramp = (t, t0, d = 0.6) => ease((t - t0) / d);                 // 0 -> 1, starting at t0, over d s
const win = (t, t0, t1, d = 0.6) => ramp(t, t0, d) * (1 - ramp(t, t1, d)); // in at t0, out at t1
const lerp = (a, b, u) => a + (b - a) * u;
const hexA = (hex, a) => { const n = parseInt(hex.slice(1), 16); return `rgba(${n >> 16 & 255},${n >> 8 & 255},${n & 255},${a})`; };
const mixHex = (a, b, u) => {
  const A = parseInt(a.slice(1), 16), B = parseInt(b.slice(1), 16);
  const ch = s => Math.round(lerp(A >> s & 255, B >> s & 255, u));
  return '#' + ((ch(16) << 16) | (ch(8) << 8) | ch(0)).toString(16).padStart(6, '0');
};

function setPill(text, color) {
  document.getElementById('pilltxt').textContent = text;
  document.querySelector('#pill .dot').style.background = color;
}
function setTitle(text, color = C.teacher) {
  const el = document.getElementById('ttl'); el.textContent = text; el.style.color = color;
}

// ---- materials
const solid = (color, opacity = 0.82, emissive = 0.16) => new THREE.MeshStandardMaterial({
  color, emissive: color, emissiveIntensity: emissive, roughness: 0.55, metalness: 0.05, transparent: true, opacity });
const flat = (color, opacity = 1) => new THREE.MeshBasicMaterial({ color, transparent: true, opacity });
const lineMat = (color, opacity = 0.5) => new THREE.LineBasicMaterial({ color, transparent: true, opacity });

// ---- fading: every material keeps its own base opacity; materials marked userData.dyn are set by hand
function fade(o, a) {
  a = clamp(a);
  o.traverse(n => {
    if (n.isCSS2DObject) { n.element.style.opacity = a; return; }
    for (const m of n.material ? [].concat(n.material) : []) {
      if (m.userData.dyn) continue;
      if (m.userData.base === undefined) m.userData.base = m.opacity;
      m.opacity = m.userData.base * a;
    }
  });
  o.visible = a > 0.004;
  o.userData.alpha = a;
}
function pop(o, a, s0 = 0.75) {
  fade(o, a);
  const s = (o.userData.s ?? 1) * (s0 + (1 - s0) * easeOut(a));
  o.scale.setScalar(s);
}

// ---- builders
function add(o, pos) { if (pos) o.position.copy(pos); scene.add(o); return o; }

function tag(html, pos, { color = C.text, border, cls = '', cx = 0.5, cy = 0.5 } = {}) {
  const el = document.createElement('div');
  el.className = 'tag ' + cls;
  el.innerHTML = html;
  el.style.color = color;
  el.style.borderColor = border || hexA(color, 0.55);
  const o = new CSS2DObject(el);
  o.center.set(cx, cy);
  add(o, pos);
  fade(o, 0);
  return o;
}

function stack(n, h, color, { t = 0.09, gap = 0.05, d = h, opacity = 0.8, edge = 0.45 } = {}) {
  const g = new THREE.Group();
  const len = n * t + (n - 1) * gap;
  const geo = new THREE.BoxGeometry(t, h, d);
  const eg = new THREE.EdgesGeometry(geo);
  for (let i = 0; i < n; i++) {
    const m = new THREE.Mesh(geo, solid(color, opacity));
    m.position.x = -len / 2 + t / 2 + i * (t + gap);
    m.add(new THREE.LineSegments(eg, lineMat(mixHex(color, '#ffffff', 0.55), edge)));
    g.add(m);
  }
  g.userData.len = len;
  return g;
}

function box(w, h, d, color, opacity = 0.9) {
  const m = new THREE.Mesh(new THREE.BoxGeometry(w, h, d), solid(color, opacity, 0.25));
  m.add(new THREE.LineSegments(new THREE.EdgesGeometry(m.geometry), lineMat(mixHex(color, '#ffffff', 0.6), 0.6)));
  return m;
}

function sphere(r, color, opacity = 0.95) {
  return new THREE.Mesh(new THREE.SphereGeometry(r, 32, 16), solid(color, opacity, 0.35));
}

// image panel with a thin dark backing; tex may be null (dark placeholder)
function panel(tex, s, { frame = '#5f7088' } = {}) {
  const g = new THREE.Group();
  const back = new THREE.Mesh(new THREE.BoxGeometry(s + 0.06, s + 0.06, 0.05), solid('#141b27', 0.95, 0));
  back.position.z = -0.03;
  const img = new THREE.Mesh(new THREE.PlaneGeometry(s, s),
    new THREE.MeshBasicMaterial({ map: tex, color: tex ? '#ffffff' : '#1a2230', transparent: true, fog: false }));
  const edge = new THREE.LineSegments(new THREE.EdgesGeometry(new THREE.PlaneGeometry(s + 0.06, s + 0.06)), lineMat(frame, 0.85));
  edge.position.z = 0.002;
  g.add(back, img, edge);
  g.userData.img = img; g.userData.size = s;
  return g;
}
// extra image layer on a panel, opacity set by hand (crossfades, overlays)
function layer(p, tex, z = 0.004) {
  const m = new THREE.Mesh(p.userData.img.geometry,
    new THREE.MeshBasicMaterial({ map: tex, transparent: true, opacity: 0, fog: false, depthWrite: false }));
  m.material.userData.dyn = true;
  m.position.z = z;
  p.add(m);
  return m;
}
const setLayer = (m, p, a) => { m.material.opacity = (p.userData.alpha ?? 1) * clamp(a); };

function rings(r, { spread = 0.12, tube = 0.032 } = {}) {
  const g = new THREE.Group();
  BANDS.forEach((b, i) => {
    const m = new THREE.Mesh(new THREE.TorusGeometry(r, tube, 12, 96), flat(C[b], 0.95));
    m.rotation.y = Math.PI / 2;
    m.position.x = (i - 1.5) * spread;
    m.userData.col = new THREE.Color(C[b]);
    g.add(m);
  });
  return g;
}
function bandBlock(h) {
  const g = new THREE.Group();
  const core = box(0.34, h * 0.78, h * 0.78, C.bandCore, 0.85);
  const rg = rings(h * 0.72);
  g.add(core, rg);
  g.userData.rings = rg;
  return g;
}
function pulseRings(block, p) {
  const rg = block.userData.rings;
  rg.children.forEach(m => m.material.color.copy(m.userData.col).lerp(WHITE, 0.5 * clamp(p)));
  rg.scale.setScalar(1 + 0.14 * clamp(p));
}

// glowing dots that run along a path
let DOT_TEX = null;
function dotTexture() {
  const c = document.createElement('canvas'); c.width = c.height = 64;
  const x = c.getContext('2d');
  const g = x.createRadialGradient(32, 32, 0, 32, 32, 32);
  g.addColorStop(0, 'rgba(255,255,255,1)'); g.addColorStop(0.28, 'rgba(255,255,255,0.95)');
  g.addColorStop(0.55, 'rgba(255,255,255,0.3)'); g.addColorStop(1, 'rgba(255,255,255,0)');
  x.fillStyle = g; x.fillRect(0, 0, 64, 64);
  const t = new THREE.CanvasTexture(c); t.colorSpace = THREE.SRGBColorSpace;
  return t;
}
class Flow {
  // points: Vector3[] or a Curve; spacing: distance between dots; speed: units per second
  constructor(points, { spacing = 0.42, size = 0.22, speed = 1.3, colors = [C.flowA, C.flowB] } = {}) {
    DOT_TEX ??= dotTexture();
    this.curve = points.isCurve ? points : new THREE.CatmullRomCurve3(points, false, 'centripetal');
    this.len = this.curve.getLength();
    this.count = Math.max(2, Math.round(this.len / spacing));
    this.speed = speed;
    const geo = new THREE.BufferGeometry();
    this.pos = new Float32Array(this.count * 3);
    this.col = new Float32Array(this.count * 3);
    geo.setAttribute('position', new THREE.BufferAttribute(this.pos, 3));
    geo.setAttribute('color', new THREE.BufferAttribute(this.col, 3));
    this.base = Array.from({ length: this.count }, (_, i) => new THREE.Color(colors[i % colors.length]));
    this.pts = new THREE.Points(geo, new THREE.PointsMaterial({ size, map: DOT_TEX, vertexColors: true, transparent: true,
      depthWrite: false, blending: THREE.AdditiveBlending, sizeAttenuation: true }));
    this.pts.frustumCulled = false;
    scene.add(this.pts);
  }
  // t0: when the first dot leaves the start; the stream front then moves at `speed`
  update(t, t0, alpha = 1) {
    const head = (t - t0) * this.speed / this.len;
    for (let i = 0; i < this.count; i++) {
      const u = ((t * this.speed / this.len) + i / this.count) % 1;
      const p = this.curve.getPointAt(u);
      this.pos[i * 3] = p.x; this.pos[i * 3 + 1] = p.y; this.pos[i * 3 + 2] = p.z;
      let k = head > 0 && u <= head ? clamp(alpha) : 0;
      k *= clamp(u / 0.03) * clamp((1 - u) / 0.03);
      this.col[i * 3] = this.base[i].r * k; this.col[i * 3 + 1] = this.base[i].g * k; this.col[i * 3 + 2] = this.base[i].b * k;
    }
    this.pts.geometry.attributes.position.needsUpdate = true;
    this.pts.geometry.attributes.color.needsUpdate = true;
  }
}

// solid thin tube along a curve, drawn progressively with reveal()
function tube(curve, { r = 0.018, color = C.arc, opacity = 0.8, seg = 160 } = {}) {
  const m = new THREE.Mesh(new THREE.TubeGeometry(curve, seg, r, 6, false), flat(color, opacity));
  m.userData.seg = seg;
  scene.add(m);
  return m;
}
function reveal(m, f) {
  if (m.isInstancedMesh) { m.count = Math.floor(clamp(f) * m.userData.n); m.visible = m.count > 0; return; }
  m.geometry.setDrawRange(0, Math.floor(clamp(f) * m.userData.seg) * 36);
  m.visible = f > 0.001;
}
// dashed line made of short cylinders (thicker than a 1 px GL line)
function dashed(curve, { r = 0.013, dash = 0.13, gap = 0.09, color = C.note, opacity = 0.9 } = {}) {
  const L = curve.getLength();
  const n = Math.max(1, Math.floor(L / (dash + gap)));
  const mesh = new THREE.InstancedMesh(new THREE.CylinderGeometry(r, r, 1, 6), flat(color, opacity), n);
  const up = V(0, 1, 0), q = new THREE.Quaternion(), mtx = new THREE.Matrix4();
  for (let i = 0; i < n; i++) {
    const a = curve.getPointAt(i * (dash + gap) / L), b = curve.getPointAt(Math.min(1, (i * (dash + gap) + dash) / L));
    const dir = b.clone().sub(a); const len = Math.max(dir.length(), 1e-4);
    q.setFromUnitVectors(up, dir.normalize());
    mtx.compose(a.clone().add(b).multiplyScalar(0.5), q, V(1, len, 1));
    mesh.setMatrixAt(i, mtx);
  }
  mesh.userData.n = n;
  mesh.frustumCulled = false;
  scene.add(mesh);
  return mesh;
}
const curve = (pts) => new THREE.CatmullRomCurve3(pts, false, 'centripetal');

// floor grid, 1-unit cells. Lines stop at z = zmax (in front of every camera): SwiftShader drops
// GL lines that cross behind the camera, so a GridHelper centred on the camera loses its depth lines.
function floor(y = 0, { x = 46, zmin = -46, zmax = 5 } = {}) {
  const v = [];
  for (let i = -x; i <= x; i++) v.push(i, y, zmin, i, y, zmax);
  for (let k = zmin; k <= zmax; k++) v.push(-x, y, k, x, y, k);
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(v, 3));
  const g = new THREE.LineSegments(geo, new THREE.LineBasicMaterial({ color: C.grid, transparent: true, opacity: 0.8, depthWrite: false }));
  scene.add(g);
  return g;
}

// ---- camera: keys [t, [x,y,z] position, [x,y,z] look-at]; smooth (C1) through all keys
function monotone(xs, ys) {
  const n = xs.length, d = [], m = new Array(n).fill(0);
  for (let i = 0; i < n - 1; i++) d[i] = (ys[i + 1] - ys[i]) / (xs[i + 1] - xs[i]);
  for (let i = 1; i < n - 1; i++) m[i] = d[i - 1] * d[i] <= 0 ? 0 : (d[i - 1] + d[i]) / 2;
  for (let i = 0; i < n - 1; i++) {
    if (d[i] === 0) { m[i] = m[i + 1] = 0; continue; }
    const a = m[i] / d[i], b = m[i + 1] / d[i], h = a * a + b * b;
    if (h > 9) { const s = 3 / Math.sqrt(h); m[i] = s * a * d[i]; m[i + 1] = s * b * d[i]; }
  }
  return x => {
    if (x <= xs[0]) return ys[0];
    if (x >= xs[n - 1]) return ys[n - 1];
    let i = 0; while (x > xs[i + 1]) i++;
    const h = xs[i + 1] - xs[i], t = (x - xs[i]) / h, t2 = t * t, t3 = t2 * t;
    return (2 * t3 - 3 * t2 + 1) * ys[i] + (t3 - 2 * t2 + t) * h * m[i] + (-2 * t3 + 3 * t2) * ys[i + 1] + (t3 - t2) * h * m[i + 1];
  };
}
function camPath(keys) {
  const P = curve(keys.map(k => V(...k[1]))), L = curve(keys.map(k => V(...k[2])));
  const s = monotone(keys.map(k => k[0]), keys.map((_, i) => i));
  return t => { const u = s(t) / (keys.length - 1); return [P.getPoint(u), L.getPoint(u)]; };
}

// ---- assets
const loader = new THREE.TextureLoader();
async function tex(name) {
  const t = await loader.loadAsync('assets/' + name);
  t.colorSpace = THREE.SRGBColorSpace;
  t.anisotropy = 4;
  return t;
}
const texs = names => Promise.all(names.map(tex));
let SHAPES = null;
async function shapes() {
  SHAPES ??= (await (await fetch('assets/shapes.json')).json()).shapes;
  return SHAPES;
}

// ---- band masks: same formula as patches/shaped_bands.py band_masks (without the tiny DFT-mirror averaging)
const sig = x => 1 / (1 + Math.exp(-x));
function maskAt(p, u, v, tau) {
  const dot = sig((p.dot_r - Math.hypot(u, v)) / tau);
  const ts = p.star_theta, a = p.star_size * p.star_aspect, b = p.star_size / p.star_aspect, pw = p.star_p;
  const x = Math.cos(ts) * v + Math.sin(ts) * u, y = -Math.sin(ts) * v + Math.cos(ts) * u;
  const g = Math.pow(Math.pow((Math.abs(x) + 1e-4) / a, pw) + Math.pow((Math.abs(y) + 1e-4) / b, pw), 1 / pw);
  const star = sig(p.star_size * (1 - g) / tau);
  const tl = p.lobe_theta;
  const ul = Math.cos(tl) * u - Math.sin(tl) * v, vl = Math.sin(tl) * u + Math.cos(tl) * v;
  const lobe = sig((Math.abs(vl) - p.lobe_vertex - p.lobe_curv * ul * ul) / tau);
  return [dot, star * (1 - dot), lobe * (1 - dot) * (1 - star), (1 - dot) * (1 - star) * (1 - lobe)];
}
function bandAreas(p, n = 64, tau = 0.05) {
  const s = [0, 0, 0, 0];
  for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) {
    const m = maskAt(p, (i - n / 2) / (n / 2), (j - n / 2) / (n / 2), tau);
    for (let k = 0; k < 4; k++) s[k] += m[k];
  }
  return s.map(x => x / (n * n));
}
function lerpShape(a, b, u) {
  const o = {};
  for (const k of ['dot_r', 'star_theta', 'star_p', 'star_size', 'star_aspect', 'lobe_vertex', 'lobe_curv', 'lobe_theta']) o[k] = lerp(a[k], b[k], u);
  return o;
}
// coloured band overlay drawn on a canvas, put on top of a spectrum panel
class MaskOverlay {
  constructor(n = 256) {
    this.n = n;
    this.cv = document.createElement('canvas'); this.cv.width = this.cv.height = n;
    this.ctx = this.cv.getContext('2d');
    this.img = this.ctx.createImageData(n, n);
    this.tex = new THREE.CanvasTexture(this.cv);
    this.tex.colorSpace = THREE.SRGBColorSpace;
    this.rgb = BANDS.map(b => { const v = parseInt(C[b].slice(1), 16); return [v >> 16 & 255, v >> 8 & 255, v & 255]; });
    this.lab = new Uint8Array(n * n);
  }
  // rev: per-band reveal 0..1 (shapes grow in); fill: opacity of the coloured fill
  draw(p, rev = [1, 1, 1, 1], { fill = 0.5, restFill = 0.12, tau = 0.012 } = {}) {
    const q = { ...p };
    q.dot_r = p.dot_r * rev[0];
    q.star_size = Math.max(1e-3, p.star_size * rev[1]);
    q.lobe_vertex = p.lobe_vertex + (1.7 - p.lobe_vertex) * (1 - rev[2]);
    const n = this.n, d = this.img.data, lab = this.lab;
    const fa = [fill * clamp(rev[0] * 3), fill * clamp(rev[1] * 3), fill * clamp(rev[2] * 3), restFill * rev[3]];
    for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) {
      const m = maskAt(q, (i - n / 2) / (n / 2), (j - n / 2) / (n / 2), tau);
      let r = 0, g = 0, b = 0, a = 0, best = 3;
      for (let k = 0; k < 4; k++) {
        const w = m[k] * fa[k];
        r += this.rgb[k][0] * w; g += this.rgb[k][1] * w; b += this.rgb[k][2] * w; a += w;
        if (k < 3 && m[k] > 0.5) best = Math.min(best, k);
      }
      const o = (i * n + j) * 4;
      d[o] = a > 0 ? r / a : 0; d[o + 1] = a > 0 ? g / a : 0; d[o + 2] = a > 0 ? b / a : 0; d[o + 3] = 255 * clamp(a);
      lab[i * n + j] = best;
    }
    // outlines where the band changes (2 px), in the colour of the higher-priority band
    for (let i = 0; i < n - 1; i++) for (let j = 0; j < n - 1; j++) {
      const l = lab[i * n + j], r = lab[i * n + j + 1], dn = lab[(i + 1) * n + j];
      if (l === r && l === dn) continue;
      const k = Math.min(l, r, dn);
      if (k > 2) continue;
      const al = 255 * clamp(rev[k] * 4);
      for (const o of [(i * n + j) * 4, (i * n + j + 1) * 4, ((i + 1) * n + j) * 4]) {
        d[o] = this.rgb[k][0]; d[o + 1] = this.rgb[k][1]; d[o + 2] = this.rgb[k][2]; d[o + 3] = Math.max(d[o + 3], al);
      }
    }
    this.ctx.putImageData(this.img, 0, 0);
    this.tex.needsUpdate = true;
  }
}

// ---- a small timeline helper: show(o, t0, {t1, d, pop}) registers an object to appear at t0 (and leave at t1)
function timeline() {
  const items = [];
  const show = (o, t0, { t1 = Infinity, d = 0.55, pop: p = !o.isCSS2DObject, s0 = 0.75 } = {}) => { items.push({ o, t0, t1, d, p, s0 }); return o; };
  const run = t => { for (const it of items) { const a = win(t, it.t0, it.t1, it.d); it.p ? pop(it.o, a, it.s0) : fade(it.o, a); } };
  return { show, run };
}

// ================================================================== the BandIR U-Net (used by overview and dcpt)
// x: flow direction, y: up, levels go down to 1/8 resolution and back. Real block counts: 4, 6, 6, 8 / 6, 6, 4 + 4.
function unet({ ox = 0, oy = 0, sx = 1, sy = 1, color = C.block } = {}) {
  const sc = Math.min(sx, sy);
  const LV = { 1: [3.4, 1.7], 2: [2.35, 1.3], 3: [1.4, 0.95], 4: [0.62, 0.72] };
  const spec = [
    ['emb', 'conv', -9.0, 1], ['e1', 'stack', -8.0, 1, 4], ['e2', 'stack', -6.1, 2, 6], ['e3', 'stack', -4.25, 3, 6],
    ['lat', 'stack', -2.15, 4, 8], ['f1', 'band', -0.55, 4], ['d3', 'stack', 1.15, 3, 6], ['f2', 'band', 2.75, 3],
    ['d2', 'stack', 4.45, 2, 6], ['f3', 'band', 6.1, 2], ['d1', 'stack', 7.75, 1, 4], ['ref', 'stack', 8.75, 1, 4],
    ['oc', 'conv', 9.7, 1]];
  const N = {};
  for (const [k, kind, x, lv, n] of spec) {
    const [y, h0] = LV[lv], h = h0 * sc;
    const o = kind === 'stack' ? stack(n, h, k === 'ref' ? C.blockRef : color, { t: 0.09 * sc, gap: 0.05 * sc })
      : kind === 'conv' ? stack(1, h, C.conv, { t: 0.1 * sc }) : bandBlock(h);
    add(o, V(ox + x * sx, oy + y * sy, 0));
    fade(o, 0);
    N[k] = { o, p: o.position.clone(), h };
  }
  N.arcs = [['e1', 'd1', 2.0], ['e2', 'd2', 1.75], ['e3', 'd3', 1.5]].map(([a, b, rise]) => {
    const p0 = N[a].p.clone().add(V(0, N[a].h / 2 + 0.02)), p2 = N[b].p.clone().add(V(0, N[b].h / 2 + 0.02));
    const c = V((p0.x + p2.x) / 2, 2 * (Math.max(p0.y, p2.y) + rise * sy) - (p0.y + p2.y) / 2, 0);
    return tube(new THREE.QuadraticBezierCurve3(p0, c, p2), { r: 0.017 * Math.max(sc, 0.7) });
  });
  N.order = ['emb', 'e1', 'e2', 'e3', 'lat', 'f1', 'd3', 'f2', 'd2', 'f3', 'd1', 'ref', 'oc'];
  return N;
}

// ================================================================== clip 1: overview of the teacher
async function clipOverview() {
  const T = TXT.overview;
  setPill(T.pill, C.flowB); setTitle(T.title);
  floor(0);
  const [tin, tout] = await texs(['img_hazerain_in.jpg', 'img_hazerain_out.jpg']);
  const N = unet();
  const { show, run } = timeline();

  const inP = add(panel(tin, 1.9), V(-10.5, 3.4, 0)); inP.rotation.y = 0.32;
  const outP = add(panel(null, 1.9), V(11.75, 3.4, 0)); outP.rotation.y = -0.32;
  const outImg = layer(outP, tout);
  const plus = add(sphere(0.17, C.note), V(10.45, 3.4, 0));
  const plusTag = tag('+', V(10.45, 3.4, 0.3), { cls: 'plain big', color: '#10141c' });

  // build-up, input to output
  const seq = [inP, ...N.order.map(k => N[k].o), plus, outP];
  seq.forEach((o, i) => show(o, 0.25 + i * 0.15));
  show(plusTag, 0.25 + 14 * 0.15);
  const arcT = [2.0, 1.8, 1.6];

  // main data path through every block
  const path = [V(-10.5, 3.4), ...N.order.map(k => N[k].p), V(10.45, 3.4), V(11.75, 3.4)];
  const flow = new Flow(path, { spacing: 0.42, speed: 2.4 });

  // the degraded image is also an input of every band block (I in FreModuleBands.forward)
  const feeds = ['f1', 'f2', 'f3'].map(k => {
    const p = N[k].p;
    return curve([V(-10.5, 2.4, 0), V(-9.8, 0.35, -1.8), V(p.x - 1.2, 0.3, -1.8), V(p.x, p.y - 0.15, -0.55), p.clone()]);
  });
  const feedLines = feeds.map(c => dashed(c, { color: C.note, opacity: 0.85 }));
  const thumbs = feeds.map(() => { const p = panel(tin, 0.5, { frame: C.note }); add(p); fade(p, 0); return p; });
  const resid = dashed(new THREE.QuadraticBezierCurve3(V(-10.5, 4.42, 0), V(0, 9.9, 0), V(10.45, 3.62, 0)),
    { color: C.note, opacity: 0.7, dash: 0.16, gap: 0.12 });

  // labels
  show(tag(T.input, V(-10.5, 4.45), { cy: 1 }), 0.6);
  show(tag(T.enc, V(-4.3, 4.7), { cy: 1, color: C.teacher }), 1.2);
  show(tag(T.latent, V(-3.2, 0.05, 0.9), { cy: 0, color: C.teacher }), 1.8);
  show(tag(T.dec, V(5.0, 4.7), { cy: 1, color: C.teacher }), 2.4);
  show(tag(T.out, V(11.75, 4.45), { cy: 1, color: C.out }), 10.4);
  show(tag(T.band(), V(3.6, 0.05, 2.4), { cy: 0, color: C.text }), 5.2);
  show(tag(T.feed, V(-7.4, 0.35, -1.8), { cy: 0, color: C.note }), 8.0);
  show(tag(T.res, V(10.6, 2.45, 0.4), { cx: 1, cy: 0, color: C.note, cls: 'small' }), 11.0);

  const cam = camPath([
    [0, [0.6, 9.8, 26.5], [0.6, 2.7, 0]],
    [4.6, [-1.6, 8.2, 22.5], [0.3, 2.6, 0]],
    [7.2, [3.2, 5.0, 12.4], [2.6, 1.8, 0]],
    [10.0, [-3.6, 9.0, 14.0], [-2.8, 1.3, -1.0]],
    [12.6, [1.4, 8.0, 24.0], [0.7, 2.7, 0]],
    [15, [2.4, 7.6, 23.4], [0.7, 2.7, 0]],
  ]);

  return t => {
    run(t);
    N.arcs.forEach((a, i) => reveal(a, ramp(t, arcT[i], 1.2)));
    flow.update(t, 1.4);
    // band blocks light up one after the other, then again when the image arrives
    ['f1', 'f2', 'f3'].forEach((k, i) => {
      const hi = Math.max(win(t, 5.0 + 0.35 * i, 6.6 + 0.35 * i, 0.4), win(t, 9.35 + 0.25 * i, 9.9 + 0.25 * i, 0.25));
      pulseRings(N[k].o, hi);
    });
    feeds.forEach((c, i) => {
      reveal(feedLines[i], ramp(t, 7.5 + 0.25 * i, 1.4) * (1 - 0.5 * ramp(t, 11.5, 1)));
      const u = ramp(t, 7.8 + 0.25 * i, 1.6);
      const th = thumbs[i];
      th.position.copy(c.getPointAt(clamp(u)));
      th.quaternion.copy(camera.quaternion);
      th.userData.s = 1 - 0.7 * ramp(t, 9.1 + 0.25 * i, 0.4);
      pop(th, win(t, 7.8 + 0.25 * i, 9.3 + 0.25 * i, 0.3));
    });
    reveal(resid, ramp(t, 10.6, 1.0));
    setLayer(outImg, outP, ramp(t, 10.2, 1.0));
    return cam(t);
  };
}

// ================================================================== clip 2: inside a band block (split into 4 bands)
async function clipBandSplit() {
  const T = TXT.bandsplit;
  setPill(T.pill, C.flowB); setTitle(T.title);
  floor(0);
  const S = await shapes();
  const p = S['haze+rain (CDD-11)'];
  const [tin, tspec, ...rest] = await texs(['img_hazerain_in.jpg', 'spec_hazerain.png',
    ...BANDS.map(b => `specband_${b}.png`), ...BANDS.map(b => `band_${b}.png`)]);
  const tSB = rest.slice(0, 4), tB = rest.slice(4);
  const { show, run } = timeline();

  const I = add(panel(tin, 2.0), V(-8.7, 2.2, 0));
  const conv = add(stack(1, 1.8, C.conv, { t: 0.1 }), V(-7.15, 2.2, 0));
  const P = add(stack(4, 1.8, C.feat, { t: 0.08, gap: 0.07 }), V(-6.2, 2.2, 0));
  const spec = add(panel(tspec, 2.7), V(-3.0, 2.2, 0));
  const ov = new MaskOverlay(256);
  const ovL = layer(spec, ov.tex, 0.006);
  [I, conv, P, spec].forEach((o, i) => show(o, 0.3 + 0.5 * i, { d: 0.6 }));
  show(tag(T.input, V(-8.7, 3.3), { cy: 1 }), 0.5);
  show(tag(T.conv, V(-7.15, 1.2), { cy: 0, cls: 'small', color: C.note }), 0.9);
  show(tag(T.P, V(-6.2, 3.2), { cy: 1, cls: 'small', color: C.feat }), 1.3);
  show(tag(T.fft, V(-3.0, 3.65), { cy: 1, color: '#bcd7f2' }), 2.3);
  show(tag(T.fftNote, V(-3.0, 0.75, 0.2), { cy: 0, cls: 'small', color: C.dim }), 2.8, { t1: 9.3 });
  const flow = new Flow([V(-8.7, 2.2), V(-7.15, 2.2), V(-6.2, 2.2), V(-4.4, 2.2), V(-3.0, 2.2)], { speed: 1.4, spacing: 0.36 });

  // SGB reads P and outputs 8 shape numbers
  const sgb = add(box(1.1, 0.55, 0.55, C.sgb), V(-5.1, 5.0, 0)); show(sgb, 4.2, { t1: 9.6 });
  show(tag(T.sgb, V(-5.1, 5.4), { cy: 1, color: C.sgb }), 4.4, { t1: 9.4 });
  const sgbIn = dashed(curve([V(-6.2, 3.15), V(-6.0, 4.3), V(-5.6, 4.85)]), { color: C.sgb });
  const B = { star_theta: [-Math.PI / 8, Math.PI / 8], star_p: [0.4, 1], star_size: [0.4, 0.95], star_aspect: [2 / 3, 1.5],
    lobe_vertex: [0.4, 0.9], lobe_curv: [0.1, 1.5], lobe_theta: [-Math.PI / 6, Math.PI / 6] };
  const keys = ['dot_r', 'star_theta', 'star_p', 'star_size', 'star_aspect', 'lobe_vertex', 'lobe_curv', 'lobe_theta'];
  const tokCol = [C.dot, C.star, C.star, C.star, C.star, C.lobe, C.lobe, C.lobe];
  const tokens = keys.map((k, i) => {
    const v = k === 'dot_r' ? clamp(p.dot_r / 0.5) : (p[k] - B[k][0]) / (B[k][1] - B[k][0]);
    const h = 0.14 + 0.5 * clamp(v);
    const m = box(0.14, h, 0.14, tokCol[i], 0.95);
    m.userData.home = V(-4.15 + i * 0.22, 5.0 - 0.27 + h / 2, 0);
    add(m, m.userData.home); fade(m, 0);
    return m;
  });
  const specTop = V(-3.0, 3.1, 0.1);

  // 4 masked spectra (cards) and 4 band maps
  const Y = [4.35, 3.2, 2.05, 0.9];
  const cards = BANDS.map((b, i) => { const c = add(panel(tSB[i], 1.0, { frame: C[b] })); c.userData.s = 1; fade(c, 0); return c; });
  const maps = BANDS.map((b, i) => { const c = add(panel(tB[i], 1.0, { frame: C[b] }), V(3.4, Y[i], 0)); fade(c, 0); return c; });
  BANDS.forEach((b, i) => {
    show(tag(T.names[i], V(0.3, Y[i], 0), { cx: 1, color: C[b] }), 9.9 + 0.2 * i);
    show(maps[i], 11.3 + 0.3 * i);
    show(tag(T.desc[i], V(4.05, Y[i], 0), { cx: 0, cls: 'small', color: C[b] }), 11.6 + 0.3 * i);
  });
  show(tag(T.masks(), V(-3.0, 0.75, 0.2), { cy: 0, cls: 'small' }), 9.2, { t1: 10.6 });
  show(tag(T.split, V(0.9, 5.05), { cy: 1, cls: 'small', color: C.dim }), 10.2);
  show(tag(T.ifft, V(3.4, 5.05), { cy: 1, cls: 'small', color: C.dim }), 11.1);
  show(tag(T.sum, V(2.2, 0.05, 0.9), { cy: 0, color: C.note }), 13.0);
  const mflows = BANDS.map((b, i) => new Flow([V(1.45, Y[i]), V(2.85, Y[i])], { speed: 1.0, spacing: 0.3, colors: [C[b], C.flowA] }));

  const cam = camPath([
    [0, [-7.6, 3.9, 9.2], [-6.4, 2.4, 0]],
    [3.0, [-5.8, 3.8, 8.8], [-5.0, 2.6, 0]],
    [5.8, [-4.6, 4.6, 8.6], [-4.0, 3.3, 0]],
    [8.6, [-3.6, 3.4, 7.4], [-3.0, 2.5, 0]],
    [11.4, [0.0, 3.6, 11.0], [0.6, 2.6, 0]],
    [15, [0.0, 3.9, 13.4], [0.4, 2.6, 0]],
  ]);

  return t => {
    run(t);
    flow.update(t, 0.9, 1 - 0.6 * ramp(t, 10, 1));
    reveal(sgbIn, ramp(t, 4.0, 0.7)); sgbIn.material.opacity = 0.9 * (1 - ramp(t, 9.4, 0.6));
    // tokens: appear one by one, then fly into the spectrum
    tokens.forEach((m, i) => {
      const a = win(t, 4.9 + 0.1 * i, 7.0 + 0.08 * i, 0.35);
      const u = ease((t - (6.3 + 0.08 * i)) / 0.8);
      m.position.lerpVectors(m.userData.home, specTop, u);
      m.userData.s = 1 - 0.6 * u;
      pop(m, a);
    });
    // masks grow on the spectrum: dot, star, lobe, then the rest
    const rev = [ramp(t, 7.0, 0.7), ramp(t, 7.5, 0.8), ramp(t, 8.1, 0.8), ramp(t, 8.7, 0.6)];
    if (t > 6.9) ov.draw(p, rev);
    fade(spec, ramp(t, 1.8, 0.6) * (1 - 0.55 * ramp(t, 10.2, 0.8)));
    setLayer(ovL, spec, ramp(t, 6.95, 0.2) * (1 - 0.5 * ramp(t, 10.2, 0.8)));
    // cards come out of the spectrum and line up
    cards.forEach((c, i) => {
      const u = ease((t - (9.4 + 0.2 * i)) / 1.1);
      c.position.lerpVectors(V(-3.0, 2.2, 0.03 + 0.02 * i), V(0.9, Y[i], 0), u);
      c.userData.s = lerp(2.7, 1.0, u);
      pop(c, ramp(t, 9.3 + 0.2 * i, 0.4), 1);
    });
    mflows.forEach((f, i) => f.update(t, 10.9 + 0.3 * i));
    return cam(t);
  };
}

// ================================================================== clip 3: cross-attention, BSA and merge
async function clipBSA() {
  const T = TXT.bsa;
  setPill(T.pill, C.flowB); setTitle(T.title);
  floor(0);
  const tB = await texs(BANDS.map(b => `band_${b}.png`));
  const { show, run } = timeline();
  const Y = [4.45, 3.3, 2.15, 1.0], yc = 2.72;

  const X = add(stack(4, 1.6, C.block, { t: 0.08, gap: 0.07 }), V(-9.8, yc, 0));
  show(X, 0.2); show(tag(T.X, V(-9.8, yc + 1.0), { cy: 1, color: C.teacher }), 0.4);
  const cards = BANDS.map((b, i) => show(add(panel(tB[i], 1.0, { frame: C[b] }), V(-7.7, Y[i], 0)), 0.3 + 0.15 * i));
  BANDS.forEach((b, i) => show(tag(b, V(-8.25, Y[i] + 0.5), { cx: 0, cy: 0, cls: 'small', color: C[b] }), 0.5 + 0.15 * i));

  // 4 cross-attentions: q = band, k/v = X
  const cas = BANDS.map((b, i) => show(add(box(0.5, 0.5, 0.5, C.ca, 0.85), V(-5.6, Y[i], 0)), 1.4 + 0.15 * i));
  BANDS.forEach((b, i) => show(tag('CA', V(-5.6, Y[i], 0.3), { cls: 'small plain', color: '#1b2230' }), 1.6 + 0.15 * i));
  show(tag(T.ca, V(-5.6, 5.25), { cy: 1, color: C.text }), 2.0, { t1: 4.8 });
  show(tag(T.ca, V(-6.2, 5.25), { cy: 1, color: C.text }), 11.2);
  const xl = BANDS.map((b, i) => dashed(curve([V(-9.55, yc, 0), V(-8.8, Y[i], -0.9), V(-6.4, Y[i], -0.9), V(-5.85, Y[i], 0)]),
    { color: C.teacher, opacity: 0.8 }));
  const f1 = BANDS.map((b, i) => new Flow([V(-7.15, Y[i]), V(-5.85, Y[i])], { speed: 0.9, spacing: 0.28, colors: [C[b], C.flowA] }));

  // BSA: 4 band feature layers, a pixel probe through them, and the 4x4 attention at that pixel
  const lx = [-3.75, -3.4, -3.05, -2.7];
  const layers = BANDS.map((b, i) => {
    const m = new THREE.Mesh(new THREE.BoxGeometry(0.06, 1.7, 1.7), solid(C[b], 0.42, 0.3));
    m.add(new THREE.LineSegments(new THREE.EdgesGeometry(m.geometry), lineMat(C[b], 0.9)));
    return show(add(m, V(lx[i], yc, 0)), 3.7 + 0.15 * i);
  });
  const f2 = BANDS.map((b, i) => new Flow([V(-5.35, Y[i]), V(-4.6, Y[i]), V(lx[i], yc + (1.5 - i) * 0.25)],
    { speed: 1.0, spacing: 0.3, colors: [C[b], C.flowA] }));
  const probe = add(new THREE.Mesh(new THREE.CylinderGeometry(0.035, 0.035, 1.5, 12), flat('#ffffff', 0.95)));
  probe.rotation.z = Math.PI / 2;
  const beads = BANDS.map((b, i) => add(sphere(0.07, C[b], 1)));
  const probeTag = tag(T.probe, V(0, 0, 0), { cx: 0, cy: 1, cls: 'small', color: C.text });
  const probePos = [[3.15, 0.35], [2.25, -0.45], [3.0, -0.2], [2.6, 0.4]];
  // illustrative attention rows (each row sums to 1) for the 4 probe positions
  const Wt = [
    [[.55, .15, .15, .15], [.30, .40, .15, .15], [.15, .20, .45, .20], [.15, .15, .25, .45]],
    [[.70, .10, .10, .10], [.45, .25, .15, .15], [.30, .10, .40, .20], [.25, .10, .20, .45]],
    [[.40, .20, .25, .15], [.15, .55, .15, .15], [.10, .15, .60, .15], [.10, .20, .30, .40]],
    [[.60, .20, .10, .10], [.25, .45, .15, .15], [.20, .15, .45, .20], [.20, .15, .15, .50]],
  ];
  const gx = -0.75, ts = 0.38, tg = 0.07;
  const tiles = [];
  for (let r = 0; r < 4; r++) for (let c = 0; c < 4; c++) {
    const m = new THREE.Mesh(new THREE.BoxGeometry(ts, ts, 0.05), new THREE.MeshBasicMaterial({ color: '#26324a', transparent: true }));
    m.userData.row = r; m.userData.colr = c;
    tiles.push(add(m, V(gx + (c - 1.5) * (ts + tg), yc + (1.5 - r) * (ts + tg), 0)));
  }
  const grid = new THREE.Group(); tiles.forEach(m => grid.add(m)); scene.add(grid); show(grid, 4.6, { pop: false });
  BANDS.forEach((b, i) => {
    const mark = `<i class="sw" style="background:${C[b]};margin:0"></i>`;
    show(tag(mark, V(gx - 2 * (ts + tg) - 0.05, yc + (1.5 - i) * (ts + tg)), { cx: 1, cls: 'plain' }), 4.8);
    show(tag(mark, V(gx + (i - 1.5) * (ts + tg), yc + 2 * (ts + tg) + 0.05), { cy: 1, cls: 'plain' }), 4.8);
  });
  const rowCols = BANDS.map(b => new THREE.Color(C[b]));
  const dark = new THREE.Color('#26324a');
  show(tag(T.bsa, V(-1.6, yc + 1.3), { cy: 1, color: C.bsa }), 4.9);

  // merge: sum -> conv 1x1 -> CA(q = X, k/v = X_m) -> alpha * out + X -> decoder
  const sum = show(add(sphere(0.26, C.ca), V(1.3, yc, 0)), 8.3);
  show(tag(T.sum, V(1.3, yc, 0.4), { cls: 'plain big', color: '#1b2230' }), 8.4);
  const c11 = show(add(stack(1, 1.5, C.conv, { t: 0.1 }), V(2.3, yc, 0)), 8.7);
  show(tag(T.conv, V(2.3, yc + 0.95), { cy: 1, cls: 'small', color: C.note }), 8.9);
  const ca2 = show(add(box(0.6, 0.6, 0.6, C.ca, 0.85), V(3.75, yc, 0)), 9.1);
  show(tag('CA', V(3.75, yc, 0.36), { cls: 'small plain', color: '#1b2230' }), 9.2);
  show(tag(T.ca2, V(3.75, yc + 0.5), { cy: 1, cls: 'small', color: C.text }), 9.3);
  const al = show(add(sphere(0.2, C.sgb), V(5.15, yc, 0)), 9.6);
  show(tag(T.alpha, V(5.15, yc - 0.35), { cy: 0, cls: 'small', color: C.sgb }), 9.8);
  show(tag(T.alpha2, V(5.15, yc - 0.8), { cy: 0, cls: 'small', color: C.dim }), 10.0);
  const outS = show(add(stack(4, 1.6, C.block, { t: 0.08, gap: 0.07 }), V(6.9, yc, 0)), 10.1);
  show(tag(T.out, V(6.9, yc + 1.0), { cy: 1, color: C.teacher }), 10.3);
  const xl2 = dashed(curve([V(-9.8, yc - 0.85, 0), V(-9.2, 0.25, 1.2), V(3.2, 0.25, 1.2), V(3.75, yc - 0.32, 0.2)]),
    { color: C.teacher, opacity: 0.8 });
  const f3 = new Flow([V(-2.7, yc), V(1.3, yc), V(2.3, yc), V(3.75, yc), V(5.15, yc), V(6.9, yc)], { speed: 1.3, spacing: 0.34 });

  const cam = camPath([
    [0, [-8.4, 3.9, 9.4], [-7.2, 2.8, 0]],
    [3.2, [-6.8, 4.0, 9.2], [-6.0, 2.8, 0]],
    [5.4, [-3.6, 4.3, 8.0], [-2.4, 2.9, 0]],
    [8.2, [-2.0, 4.5, 8.2], [-1.2, 2.8, 0]],
    [10.8, [3.0, 4.3, 9.4], [3.6, 2.6, 0]],
    [14, [-1.6, 6.0, 18.2], [-1.5, 2.4, 0]],
  ]);

  return t => {
    run(t);
    xl.forEach((m, i) => reveal(m, ramp(t, 1.6 + 0.15 * i, 0.9)));
    f1.forEach((f, i) => f.update(t, 1.9 + 0.12 * i));
    f2.forEach((f, i) => f.update(t, 3.9 + 0.12 * i));
    // probe moves between pixels; attention follows
    const seg = clamp((t - 5.2) / 1.0, 0, 3);
    const k = Math.floor(seg), u = ease(seg - k), k2 = Math.min(3, k + 1);
    const yz = [lerp(probePos[k][0], probePos[k2][0], u), lerp(probePos[k][1], probePos[k2][1], u)];
    const pa = win(t, 4.5, 12.5, 0.5);
    probe.position.set((lx[0] + lx[3]) / 2, yz[0], yz[1]); fade(probe, pa);
    beads.forEach((b, i) => { b.position.set(lx[i], yz[0], yz[1]); fade(b, pa); });
    probeTag.position.set(lx[3] + 0.15, yz[0] + 0.1, yz[1]); fade(probeTag, win(t, 4.7, 7.2, 0.4));
    const wa = grid.userData.alpha ?? 0;
    tiles.forEach(m => {
      const w = lerp(Wt[k][m.userData.row][m.userData.colr], Wt[k2][m.userData.row][m.userData.colr], u);
      m.material.color.copy(dark).lerp(rowCols[m.userData.colr], clamp(w * 1.6));
      m.material.opacity = wa;
    });
    reveal(xl2, ramp(t, 9.0, 1.0));
    f3.update(t, 8.4);
    return cam(t);
  };
}

// ================================================================== clip 4: the SGB changes the shapes per image
async function clipShapes() {
  const T = TXT.shapes;
  setTitle(T.title, C.sgb);
  floor(0);
  const S = await shapes();
  const st = T.states;
  const tImg = await texs(st.map(s => s.img)), tSpec = await texs(st.map(s => s.spec));
  const { show, run } = timeline();
  const yc = 2.75;

  const inP = add(panel(tImg[0], 2.5), V(-5.7, yc, 0)); show(inP, 0.2);
  const inL = tImg.map(t => layer(inP, t, 0.004));
  const sgb = add(box(0.8, 0.55, 0.55, C.sgb), V(-3.3, yc, 0)); show(sgb, 0.5);
  show(tag(T.sgb, V(-3.3, yc + 0.45), { cy: 1, cls: 'small', color: C.sgb }), 0.6);
  const spec = add(panel(tSpec[0], 3.3), V(0.1, yc, 0)); show(spec, 0.4);
  const spL = tSpec.map(t => layer(spec, t, 0.004));
  const ov = new MaskOverlay(256);
  const ovL = layer(spec, ov.tex, 0.008);
  show(tag(T.spec, V(0.1, yc + 1.8), { cy: 1, color: C.text }), 0.6);
  show(tag(T.note, V(0.1, 0.7, 0.4), { cy: 0, cls: 'small', color: C.dim }), 1.0);
  const flow = new Flow([V(-5.7, yc), V(-3.3, yc), V(-1.65, yc)], { speed: 1.2, spacing: 0.34 });

  // band areas as 4 bars
  const bx = 2.55, maxL = 2.8, BY = [3.85, 3.2, 2.55, 1.9];
  const bars = BANDS.map((b, i) => {
    const m = new THREE.Mesh(new THREE.BoxGeometry(1, 0.32, 0.32), solid(C[b], 0.9, 0.3));
    add(m, V(bx, BY[i], 0)); show(m, 0.8 + 0.1 * i, { pop: false });
    return m;
  });
  const names = BANDS.map((b, i) => show(tag(b, V(bx - 0.12, BY[i]), { cx: 1, cls: 'small', color: C[b] }), 0.9 + 0.1 * i));
  const vals = BANDS.map((b, i) => show(tag('', V(bx, BY[i]), { cx: 0, cls: 'small plain', color: C.text }), 1.0 + 0.1 * i));
  show(tag(T.area, V(bx + 1.3, BY[0] + 0.45), { cy: 1, cls: 'small', color: C.dim }), 0.8);

  // state i is reached at times[i]; morph takes 0.8 s
  const times = [0, 2.2, 4.6, 7.0, 9.4], md = 0.8;
  const P = st.map(s => S[s.key]);
  let lastPill = -1;
  const cam = camPath([
    [0, [-1.6, 3.7, 11.6], [-0.9, 2.7, 0]],
    [12.5, [0.4, 4.1, 11.0], [-0.4, 2.6, 0]],
  ]);

  return t => {
    run(t);
    flow.update(t, 0.6);
    let i = 0; while (i + 1 < times.length && t >= times[i + 1]) i++;
    const u = i === 0 ? 1 : ease((t - times[i]) / md);
    const from = Math.max(0, i - 1);
    const p = i === 0 ? P[0] : lerpShape(P[from], P[i], u);
    ov.draw(p, [1, 1, 1, 1]);
    setLayer(ovL, spec, 1);
    st.forEach((s, k) => {
      const a = k === i ? (i === 0 ? 1 : u) : (k === from && i > 0 ? 1 : 0);
      setLayer(inL[k], inP, k === i ? a : (k === from ? 1 : 0));
      setLayer(spL[k], spec, k === i ? a : (k === from ? 1 : 0));
    });
    const ar = bandAreas(p);
    bars.forEach((m, k) => {
      const L = Math.max(0.02, ar[k] * maxL);
      m.scale.x = L; m.position.x = bx + L / 2;
      vals[k].position.set(bx + L + 0.12, BY[k], 0);
      vals[k].element.textContent = `${Math.round(ar[k] * 100)}%`;
    });
    const pi = t < times[1] + md / 2 ? 0 : i;
    if (pi !== lastPill) { setPill(st[pi].pill, st[pi].dot); lastPill = pi; }
    return cam(t);
  };
}

// ================================================================== clip 5: DCPT pre-training, then fine-tuning
async function clipDCPT() {
  const T = TXT.dcpt;
  setPill(T.pill, C.flowB);
  floor(0);
  const [tin, tout] = await texs(['img_hazerain_in.jpg', 'img_hazerain_out.jpg']);
  const { show, run } = timeline();
  const N = unet({ ox: -1.4, oy: 0.55, sx: 0.5, sy: 0.62 });
  const inP = add(panel(tin, 1.6), V(-7.9, 2.66, 0)); inP.rotation.y = 0.3;
  show(inP, 0.2); show(tag(T.input, V(-7.9, 3.55), { cy: 1 }), 0.4);
  N.order.forEach((k, i) => show(N[k].o, 0.3 + 0.08 * i));
  const flowIn = new Flow([V(-7.9, 2.66), ...N.order.map(k => N[k].p)], { speed: 1.6, spacing: 0.3, size: 0.14 });

  // taps on the 3 decoder levels -> classifier -> 11 classes
  const clsP = V(5.0, 0.75, 0);
  const cls = add(stack(5, 0.95, C.cls, { t: 0.09, gap: 0.06 }), clsP);
  const taps = ['d3', 'd2', 'd1'].map((k, i) => {
    const p = N[k].p;
    return dashed(curve([p.clone().add(V(0, -N[k].h / 2 - 0.02)), V(p.x + 0.3, 0.35, 0.5 + 0.2 * i), V(3.6, 0.7, 0.3), clsP.clone().add(V(-0.3, 0, 0))]),
      { color: C.flowB, opacity: 0.85 });
  });
  const tapLbl = tag(T.taps, V(2.0, 0.05, 1.5), { cy: 0, cls: 'small', color: C.flowB });
  const clsLbl = tag(T.cls, V(5.0, 1.4), { cy: 1, cls: 'small', color: '#c4bce8' });
  const x0 = 6.5, dx = 0.44;
  const probs = [0.02, 0.10, 0.06, 0.01, 0.02, 0.02, 0.01, 0.62, 0.08, 0.04, 0.02];  // illustrative
  const bars = probs.map((v, i) => {
    const m = new THREE.Mesh(new THREE.BoxGeometry(0.22, 1, 0.22), solid(i === T.win ? C.sgb : '#7c89a3', 0.9, 0.3));
    return add(m, V(x0 + i * dx, 0, 0));
  });
  const clsTitle = tag(T.classes, V(x0 + 5 * dx, 2.75), { cy: 1, cls: 'small', color: C.text });
  const winLbl = tag(T.winText, V(x0 + T.win * dx, 0), { cy: 1, cls: 'small', color: C.sgb });
  const accLbl = tag(T.acc, V(x0 + 5 * dx, 3.3), { cy: 1, color: C.out });
  const flowCls = new Flow([clsP.clone().add(V(0.3, 0, 0)), V(x0 - 0.3, 0.9)], { speed: 1.0, spacing: 0.25, size: 0.13 });
  const bandLbl = tag(T.bands, V(-3.4, 0.05, 1.5), { cy: 0, cls: 'small', color: C.text });
  const droppedLbl = tag(T.dropped, V(5.0, 1.45), { cy: 1, color: C.warn });

  // stage 2: fine-tuning for restoration
  const outP = add(panel(tout, 1.6), V(5.4, 2.66, 0)); outP.rotation.y = -0.3;
  const outLbl = tag(T.out, V(5.4, 3.55), { cy: 1, color: C.out });
  const initLbl = tag(T.init, V(-1.4, 0.05, 1.2), { cy: 0, cls: 'small', color: C.note });
  const flowOut = new Flow([N.oc.p, V(5.4, 2.66)], { speed: 1.6, spacing: 0.3, size: 0.14 });

  const t2 = 7.6;     // stage 2 starts
  const cam = camPath([
    [0, [0.2, 6.4, 19.8], [1.2, 1.7, 0]],
    [t2 - 0.5, [1.6, 5.6, 19.0], [1.6, 1.6, 0]],
    [t2 + 1.4, [-0.4, 5.0, 15.6], [-0.4, 1.9, 0]],
    [14, [-1.0, 5.0, 15.4], [-0.6, 1.9, 0]],
  ]);
  let titled = 0;

  return t => {
    run(t);
    flowIn.update(t, 1.2);
    const s1 = win(t, 1.8, t2, 0.6);
    N.arcs.forEach(a => reveal(a, ramp(t, 1.0, 1.0)));
    fade(cls, s1); taps.forEach((m, i) => reveal(m, ramp(t, 2.0 + 0.2 * i, 0.8)));
    taps.forEach(m => { m.material.opacity = 0.85 * (1 - ramp(t, t2, 0.6)); });
    fade(tapLbl, win(t, 2.4, t2, 0.5)); fade(clsLbl, win(t, 2.6, t2 - 0.6, 0.5));
    flowCls.update(t, 3.0, s1);
    const grow = ease((t - 3.4) / 1.4);
    const sink = ramp(t, t2, 0.9);
    bars.forEach((m, i) => {
      const h = Math.max(0.02, probs[i] * 3.4 * grow);
      m.scale.y = h; m.position.y = h / 2 - 1.2 * sink;
      fade(m, win(t, 3.3, t2, 0.5));
    });
    fade(clsTitle, win(t, 3.3, t2, 0.5));
    winLbl.position.y = Math.max(0.02, probs[T.win] * 3.4 * grow) + 0.12;
    fade(winLbl, win(t, 4.6, t2, 0.5));
    fade(accLbl, win(t, 5.2, t2, 0.5));
    fade(bandLbl, win(t, 5.6, t2, 0.5));
    ['f1', 'f2', 'f3'].forEach(k => pulseRings(N[k].o, win(t, 5.6, t2, 0.5) * (0.6 + 0.4 * Math.sin(t * 5))));
    fade(droppedLbl, win(t, t2 + 0.1, t2 + 1.9, 0.4));
    fade(initLbl, win(t, t2 + 0.6, 20, 0.5));
    pop(outP, ramp(t, t2 + 1.6, 0.6)); fade(outLbl, ramp(t, t2 + 1.9, 0.5));
    flowOut.update(t, t2 + 1.2, ramp(t, t2 + 1.2, 0.3));
    const want = t < t2 ? 1 : 2;
    if (want !== titled) { setTitle(want === 1 ? T.title1 : T.title2, want === 1 ? '#c4bce8' : C.out); titled = want; }
    return cam(t);
  };
}

// ================================================================== main
const clip = CLIPS[CLIP];
let update = null, controls = null;
window.__duration = clip.dur;
window.__fps = +(Q.get('fps') || 30);

function frame(t) {
  const [pos, look] = update(t);
  if (!controls) { camera.position.copy(pos); camera.lookAt(look); }
  else controls.update();
  renderer.render(scene, camera);
  labelRenderer.render(scene, camera);
}
window.__setTime = t => { frame(t); return true; };

(async () => {
  await Promise.all([document.fonts.load('500 21px JBM'), document.fonts.load('500 21px JBMG'), document.fonts.load('400 21px JBM')]);
  update = await clip.build();
  const [p0, l0] = update(0);
  camera.position.copy(p0); camera.lookAt(l0);
  if (Q.get('orbit') === '1') { controls = new OrbitControls(camera, labelRenderer.domElement); controls.target.copy(l0); }
  frame(0);
  window.__ready = true;
  if (RENDER) return;
  // live preview: fit to window, loop, keys
  const fit = () => { stage.style.transform = `scale(${Math.min(innerWidth / W, innerHeight / H)})`; };
  fit(); addEventListener('resize', fit);
  const clock = document.createElement('div'); clock.id = 'clock'; document.body.append(clock);
  let t = 0, last = performance.now(), paused = false;
  addEventListener('keydown', e => {
    if (e.code === 'Space') paused = !paused;
    if (e.code === 'ArrowRight') t = Math.min(clip.dur, t + 0.5);
    if (e.code === 'ArrowLeft') t = Math.max(0, t - 0.5);
    if (e.key === '0') t = 0;
  });
  const loop = now => {
    if (!paused) t += (now - last) / 1000;
    last = now;
    if (t > clip.dur + 1) t = 0;
    frame(Math.min(t, clip.dur));
    clock.textContent = `${CLIP}  t = ${t.toFixed(2)} s`;
    requestAnimationFrame(loop);
  };
  requestAnimationFrame(loop);
})();
