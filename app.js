// Gesichtertausch – läuft komplett im Browser, ohne Server.
import { FaceLandmarker, FilesetResolver } from './lib/vision_bundle.mjs';

const $ = (id) => document.getElementById(id);
const MAX_SIDE = 2048;
const state = { mode: 'transfer', a: null, b: null, c: null, busy: false, url: null };
let landmarker = null;

/* ---------- Modell laden ---------- */
async function loadModel() {
  const status = $('status');
  status.textContent = 'Gesichtserkennung wird geladen …';
  const fileset = await FilesetResolver.forVisionTasks(new URL('lib/wasm', location.href).href.replace(/\/$/, ''));
  const b64 = (await import('./models/face_landmarker.js')).default;
  const bin = Uint8Array.from(atob(b64), (ch) => ch.charCodeAt(0));
  const opts = (delegate) => ({
    baseOptions: { modelAssetBuffer: bin, delegate },
    runningMode: 'IMAGE', numFaces: 8,
    minFaceDetectionConfidence: 0.4, minFacePresenceConfidence: 0.4,
  });
  try { landmarker = await FaceLandmarker.createFromOptions(fileset, opts('GPU')); }
  catch { landmarker = await FaceLandmarker.createFromOptions(fileset, opts('CPU')); }
  status.textContent = offline ? 'Bereit. Funktioniert ab jetzt auch ohne Internet.' : 'Bereit. Deine Fotos bleiben auf dem Gerät.';
  document.body.classList.add('ready');
  update();
}

/* ---------- Gesichtsoval als geordnetes Polygon ---------- */
const OVAL = (() => {
  const con = FaceLandmarker.FACE_LANDMARKS_FACE_OVAL;
  const next = new Map(con.map((c) => [c.start, c.end]));
  const start = con[0].start, out = [start];
  for (let p = next.get(start); p !== undefined && p !== start && out.length < 100; p = next.get(p)) out.push(p);
  return out;
})();

const MOUTH = [78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308, 324, 318, 402, 317, 14, 87, 178, 88, 95];

/* ---------- Bilder einlesen ---------- */
async function readImage(file) {
  let bmp;
  try { bmp = await createImageBitmap(file, { imageOrientation: 'from-image' }); }
  catch {
    bmp = await new Promise((res, rej) => {
      const img = new Image(); img.onload = () => res(img); img.onerror = () => rej(new Error('Bild lässt sich nicht öffnen'));
      img.src = URL.createObjectURL(file);
    });
  }
  const w0 = bmp.width, h0 = bmp.height, s = Math.min(1, MAX_SIDE / Math.max(w0, h0));
  const c = document.createElement('canvas');
  c.width = Math.round(w0 * s); c.height = Math.round(h0 * s);
  c.getContext('2d').drawImage(bmp, 0, 0, c.width, c.height);
  return { canvas: c, faces: detectAll(c) };
}

// Erkennung auf dem ganzen Bild plus überlappenden Ausschnitten, damit auch kleine Gesichter in Gruppenfotos gefunden werden.
function detectAll(c) {
  const faces = [];
  const add = (lms, tx, ty, tw, th, full) => {
    for (const lm of lms) {
      const pts = lm.map((p) => [tx + p.x * tw, ty + p.y * th]);
      let x0 = 1e9, y0 = 1e9, x1 = -1e9, y1 = -1e9;
      for (const i of OVAL) { const [x, y] = pts[i]; x0 = Math.min(x0, x); y0 = Math.min(y0, y); x1 = Math.max(x1, x); y1 = Math.max(y1, y); }
      const m = 0.02 * Math.max(tw, th);
      if (!full && (x0 < tx + m || y0 < ty + m || x1 > tx + tw - m || y1 > ty + th - m)) continue;
      const fw = x1 - x0, cx = (x0 + x1) / 2, cy = (y0 + y1) / 2;
      if (faces.some((f) => Math.hypot(f.cx - cx, f.cy - cy) < 0.5 * Math.max(fw, f.box[2] - f.box[0]))) continue;
      faces.push({ pts, box: [x0, y0, x1, y1], size: fw * (y1 - y0), cx, cy });
    }
  };
  add(landmarker.detect(c).faceLandmarks, 0, 0, c.width, c.height, true);
  const tile = document.createElement('canvas'), tc = tile.getContext('2d');
  for (const [n, f] of [[2, 0.6], [3, 0.42]]) {
    const tw = Math.round(c.width * f), th = Math.round(c.height * f);
    tile.width = tw; tile.height = th;
    for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) {
      const tx = Math.round((c.width - tw) * (n > 1 ? i / (n - 1) : 0)), ty = Math.round((c.height - th) * (n > 1 ? j / (n - 1) : 0));
      tc.clearRect(0, 0, tw, th); tc.drawImage(c, tx, ty, tw, th, 0, 0, tw, th);
      add(landmarker.detect(tile).faceLandmarks, tx, ty, tw, th, false);
    }
  }
  return faces.sort((p, q) => p.box[0] - q.box[0]);
}

/* ---------- WebGL: Quellgesicht auf Zielform verformen ---------- */
let gl, glCanvas, prog, bufP, bufT, tex;
function initGL() {
  glCanvas = document.createElement('canvas');
  gl = glCanvas.getContext('webgl', { premultipliedAlpha: false, preserveDrawingBuffer: true, antialias: true });
  if (!gl) throw new Error('WebGL wird von diesem Browser nicht unterstützt.');
  const sh = (type, src) => { const s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s); return s; };
  prog = gl.createProgram();
  gl.attachShader(prog, sh(gl.VERTEX_SHADER, 'attribute vec2 p;attribute vec2 t;uniform vec2 r;varying vec2 v;void main(){v=t;gl_Position=vec4(p.x/r.x*2.0-1.0,1.0-p.y/r.y*2.0,0.0,1.0);}'));
  gl.attachShader(prog, sh(gl.FRAGMENT_SHADER, 'precision mediump float;varying vec2 v;uniform sampler2D s;void main(){gl_FragColor=vec4(texture2D(s,v).rgb,1.0);}'));
  gl.linkProgram(prog);
  bufP = gl.createBuffer(); bufT = gl.createBuffer(); tex = gl.createTexture();
}

function warp(src, srcPts, dstPts, tris, W, H) {
  if (!gl) initGL();
  glCanvas.width = W; glCanvas.height = H;
  gl.viewport(0, 0, W, H);
  gl.useProgram(prog);
  gl.bindTexture(gl.TEXTURE_2D, tex);
  gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, src);
  for (const [k, v] of [[gl.TEXTURE_MIN_FILTER, gl.LINEAR], [gl.TEXTURE_MAG_FILTER, gl.LINEAR], [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE]]) gl.texParameteri(gl.TEXTURE_2D, k, v);
  const P = new Float32Array(tris.length * 2), T = new Float32Array(tris.length * 2);
  tris.forEach((i, k) => {
    P[2 * k] = dstPts[i][0]; P[2 * k + 1] = dstPts[i][1];
    T[2 * k] = srcPts[i][0] / src.width; T[2 * k + 1] = srcPts[i][1] / src.height;
  });
  const bind = (buf, data, name) => {
    gl.bindBuffer(gl.ARRAY_BUFFER, buf); gl.bufferData(gl.ARRAY_BUFFER, data, gl.STREAM_DRAW);
    const loc = gl.getAttribLocation(prog, name); gl.enableVertexAttribArray(loc); gl.vertexAttribPointer(loc, 2, gl.FLOAT, false, 0, 0);
  };
  bind(bufP, P, 'p'); bind(bufT, T, 't');
  gl.uniform2f(gl.getUniformLocation(prog, 'r'), W, H);
  gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT);
  gl.drawArrays(gl.TRIANGLES, 0, tris.length);
  return glCanvas;
}

/* ---------- Unschärfe (Box-Blur, 2 Durchgänge ≈ Gauß) ---------- */
function blur(a, w, h, r) {
  r = Math.max(1, Math.round(r));
  let src = a, tmp = new Float32Array(a.length), out = new Float32Array(a.length);
  for (let it = 0; it < 2; it++) {
    for (let y = 0; y < h; y++) {               // horizontal
      const o = y * w; let s = 0;
      for (let x = -r; x <= r; x++) s += src[o + Math.min(w - 1, Math.max(0, x))];
      for (let x = 0; x < w; x++) {
        tmp[o + x] = s / (2 * r + 1);
        s += src[o + Math.min(w - 1, x + r + 1)] - src[o + Math.max(0, x - r)];
      }
    }
    for (let x = 0; x < w; x++) {               // vertikal
      let s = 0;
      for (let y = -r; y <= r; y++) s += tmp[Math.min(h - 1, Math.max(0, y)) * w + x];
      for (let y = 0; y < h; y++) {
        out[y * w + x] = s / (2 * r + 1);
        s += tmp[Math.min(h - 1, y + r + 1) * w + x] - tmp[Math.max(0, y - r) * w + x];
      }
    }
    src = out; out = it === 0 ? new Float32Array(a.length) : out;
  }
  return src;
}

/* ---------- Ein Gesicht einsetzen ---------- */
function swapOne(srcCanvas, srcFace, outCtx, dstFace, opt) {
  const W = outCtx.canvas.width, H = outCtx.canvas.height;
  const dst = dstFace.pts, src = srcFace.pts;
  const tris = Delaunator.from(dst).triangles;
  const warped = warp(srcCanvas, src, dst, tris, W, H);

  const [bx0, by0, bx1, by1] = dstFace.box;
  const fw = bx1 - bx0, pad = Math.round(fw * 0.25);
  const x0 = Math.max(0, Math.floor(bx0 - pad)), y0 = Math.max(0, Math.floor(by0 - pad));
  const x1 = Math.min(W, Math.ceil(bx1 + pad)), y1 = Math.min(H, Math.ceil(by1 + pad));
  const w = x1 - x0, h = y1 - y0;
  if (w < 4 || h < 4) return;

  // Maske: Gesichtsoval, leicht zur Mitte gezogen
  const mc = document.createElement('canvas'); mc.width = w; mc.height = h;
  const m2 = mc.getContext('2d', { willReadFrequently: true });
  const shrink = 1 - opt.feather * 1.2;
  let cx = 0, cy = 0; OVAL.forEach((i) => { cx += dst[i][0]; cy += dst[i][1]; }); cx /= OVAL.length; cy /= OVAL.length;
  m2.beginPath();
  OVAL.forEach((i, k) => {
    const x = cx + (dst[i][0] - cx) * shrink - x0, y = cy + (dst[i][1] - cy) * shrink - y0;
    k ? m2.lineTo(x, y) : m2.moveTo(x, y);
  });
  m2.closePath(); m2.fillStyle = '#fff'; m2.fill();
  // Offener Mund im Ziel bleibt erhalten (Zähne/Zunge), sonst entstehen verzerrte Lippen
  m2.globalCompositeOperation = 'destination-out'; m2.beginPath();
  MOUTH.forEach((i, k) => (k ? m2.lineTo(dst[i][0] - x0, dst[i][1] - y0) : m2.moveTo(dst[i][0] - x0, dst[i][1] - y0)));
  m2.closePath(); m2.fill(); m2.globalCompositeOperation = 'source-over';
  const mData = m2.getImageData(0, 0, w, h).data;

  // Verformtes Gesicht in Ausschnitt holen
  m2.clearRect(0, 0, w, h); m2.drawImage(warped, x0, y0, w, h, 0, 0, w, h);
  const wData = m2.getImageData(0, 0, w, h).data;
  const dImg = outCtx.getImageData(x0, y0, w, h), dData = dImg.data;

  const n = w * h, hard = new Float32Array(n);
  for (let i = 0; i < n; i++) hard[i] = (mData[4 * i + 3] / 255) * (wData[4 * i + 3] / 255);
  const soft = blur(hard, w, h, fw * opt.feather * 0.35);
  for (let i = 0; i < n; i++) soft[i] *= wData[4 * i + 3] / 255;

  // Farbangleichung: niederfrequente Helligkeit/Farbe des Ziels übernehmen
  let corr = null;
  if (opt.color) {
    const r = fw * 0.12, nb = blur(hard, w, h, r);
    corr = [0, 1, 2].map((c) => {
      const dd = new Float32Array(n), ww = new Float32Array(n);
      for (let i = 0; i < n; i++) { dd[i] = dData[4 * i + c] * hard[i]; ww[i] = wData[4 * i + c] * hard[i]; }
      const bd = blur(dd, w, h, r), bw = blur(ww, w, h, r), k = new Float32Array(n);
      for (let i = 0; i < n; i++) {
        const q = nb[i] > 1e-3 ? (bd[i] + 2) / (bw[i] + 2) : 1;
        k[i] = Math.min(3, Math.max(0.33, q));
      }
      return k;
    });
  }

  const strength = opt.strength;
  for (let i = 0; i < n; i++) {
    const a = soft[i] * strength;
    if (a <= 0.001) continue;
    for (let c = 0; c < 3; c++) {
      let v = wData[4 * i + c];
      if (corr) v *= corr[c][i];
      dData[4 * i + c] = dData[4 * i + c] * (1 - a) + Math.min(255, v) * a;
    }
  }
  outCtx.putImageData(dImg, x0, y0);
}

/* ---------- Ablauf ---------- */
function options() {
  return { feather: +$('feather').value / 100, strength: +$('strength').value / 100, color: $('color').checked };
}

function run() {
  const opt = options();
  let base, plan;
  if (state.mode === 'transfer') {
    if (!state.a || !state.b) return null;
    if (!state.a.faces.length) throw new Error('Im Bild „Gesicht von“ wurde kein Gesicht gefunden.');
    if (!state.b.faces.length) throw new Error('Im Bild „Einsetzen in“ wurde kein Gesicht gefunden.');
    const srcFace = state.a.faces.reduce((p, q) => (q.size > p.size ? q : p));
    let targets = state.b.faces;
    if (!$('all').checked) targets = [targets.reduce((p, q) => (q.size > p.size ? q : p))];
    base = state.b.canvas;
    plan = targets.map((t) => [state.a.canvas, srcFace, t]);
  } else {
    if (!state.c) return null;
    const f = state.c.faces;
    if (f.length < 2) throw new Error(f.length ? 'Nur ein Gesicht gefunden. Zum Tauschen braucht das Bild mindestens zwei.' : 'Kein Gesicht gefunden.');
    base = state.c.canvas;
    plan = f.map((t, i) => [base, f[(i + 1) % f.length], t]);
  }
  const out = document.createElement('canvas'); out.width = base.width; out.height = base.height;
  const ctx = out.getContext('2d', { willReadFrequently: true }); ctx.drawImage(base, 0, 0);
  for (const [sc, sf, tf] of plan) swapOne(sc, sf, ctx, tf, opt);
  return { out, count: plan.length };
}

let timer;
function update() {
  clearTimeout(timer);
  timer = setTimeout(() => {
    const msg = $('msg');
    try {
      const r = run();
      if (!r) { $('result').hidden = true; msg.textContent = state.mode === 'transfer' ? 'Wähle zwei Fotos aus.' : 'Wähle ein Foto mit mindestens zwei Gesichtern.'; return; }
      r.out.toBlob((b) => {
        if (state.url) URL.revokeObjectURL(state.url);
        state.url = URL.createObjectURL(b); state.blob = b;
        $('out').src = state.url; $('save').href = state.url;
        $('result').hidden = false;
        msg.textContent = r.count === 1 ? '1 Gesicht getauscht.' : `${r.count} Gesichter getauscht.`;
      }, 'image/jpeg', 0.92);
    } catch (e) { $('result').hidden = true; msg.textContent = e.message; }
  }, 60);
}

async function pick(slot, file) {
  if (!file || !landmarker) return;
  const box = $('slot-' + slot);
  box.classList.add('loading');
  try {
    const img = await readImage(file);
    state[slot] = img;
    const prev = box.querySelector('img');
    prev.src = img.canvas.toDataURL('image/jpeg', 0.7);
    box.classList.add('filled');
    box.querySelector('.n').textContent = img.faces.length === 1 ? '1 Gesicht' : `${img.faces.length} Gesichter`;
  } catch (e) { $('msg').textContent = e.message; }
  box.classList.remove('loading');
  update();
}

for (const s of ['a', 'b', 'c']) $('in-' + s).addEventListener('change', (e) => pick(s, e.target.files[0]));
for (const id of ['feather', 'strength', 'color', 'all']) $(id).addEventListener('input', update);
for (const t of document.querySelectorAll('[data-mode]')) t.addEventListener('click', () => {
  state.mode = t.dataset.mode;
  document.body.dataset.mode = state.mode;
  document.querySelectorAll('[data-mode]').forEach((x) => x.setAttribute('aria-selected', x === t));
  update();
});
$('flip').addEventListener('click', () => {
  [state.a, state.b] = [state.b, state.a];
  const A = $('slot-a'), B = $('slot-b');
  for (const sel of ['img', '.n']) {
    const a = A.querySelector(sel), b = B.querySelector(sel);
    if (sel === 'img') [a.src, b.src] = [b.src, a.src]; else [a.textContent, b.textContent] = [b.textContent, a.textContent];
  }
  A.classList.toggle('filled', !!state.a); B.classList.toggle('filled', !!state.b);
  update();
});
$('share').addEventListener('click', async () => {
  try {
    const f = new File([state.blob], 'gesichtertausch.jpg', { type: 'image/jpeg' });
    await navigator.share({ files: [f] });
  } catch { $('msg').textContent = 'Teilen geht hier nicht. Halte das Bild gedrückt oder nutze „Speichern“.'; }
});
if (!navigator.canShare) $('share').hidden = true;

// Im Claude-Artefakt laufen Downloads über die Plattform; sonst normaler Download-Link.
let dl = null;
if (window.claude?.use) window.claude.use('downloads').then((d) => { dl = d; }).catch(() => {});
$('save').addEventListener('click', async (e) => {
  if (!dl) return;
  e.preventDefault();
  try { await dl.save({ filename: 'gesichtertausch.jpg', data: new Uint8Array(await state.blob.arrayBuffer()) }); }
  catch { $('msg').textContent = 'Speichern abgebrochen. Du kannst das Bild auch gedrückt halten.'; }
});

let offline = false;
const sw = 'serviceWorker' in navigator ? navigator.serviceWorker.register('sw.js').then(() => { offline = true; }).catch(() => {}) : Promise.resolve();
sw.then(loadModel).catch((e) => { $('status').textContent = 'Laden fehlgeschlagen: ' + e.message; });
