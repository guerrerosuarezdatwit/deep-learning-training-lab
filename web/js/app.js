import * as THREE from 'three';
import { loadModel } from './engine.js';
import { NetworkView } from './network3d.js';
import { LandscapeView } from './landscape3d.js';
import { SpaceView } from './space3d.js';
import { NeuronView } from './neurons.js';
import { renderResults } from './results.js';
import { cmap, paintMap, robustMax } from './colors.js';

const $ = s => document.querySelector(s);
const esc = s => String(s).replace(/[&<>"']/g, c => `&#${c.charCodeAt(0)};`);

const state = {
  view: 'network', run: null, model: null, result: null,
  rgba: null, galIndex: -1, camClass: -1, cache: {}, data: {}
};

// ---------------------------------------------------------------- loading
const prog = $('#prog'), progTxt = $('#progtxt');
async function getJSON(url) { const r = await fetch(url); if (!r.ok) throw new Error(url); return r.json(); }

const index = await getJSON('data/index.json');
const gallery = await getJSON('data/gallery.json');
const atlas = await new Promise((ok, err) => {
  const im = new Image(); im.onload = () => ok(im); im.onerror = err; im.src = 'data/gallery.png';
});
const atlasCtx = (() => {
  const c = document.createElement('canvas'); c.width = atlas.width; c.height = atlas.height;
  const x = c.getContext('2d', { willReadFrequently: true }); x.drawImage(atlas, 0, 0); return x;
})();
const CLASSES = index.classes;
const runs = [...index.runs].sort((a, b) => b.test_accuracy - a.test_accuracy);

function galleryRGBA(k) {
  const r = Math.floor(k / gallery.cols), c = k % gallery.cols;
  return atlasCtx.getImageData(c * 32, r * 32, 32, 32).data;
}

async function loadRun(id) {
  if (!state.cache[id]) {
    $('#loading').style.display = ''; $('#loading').style.opacity = 1;
    progTxt.textContent = `Loading ${runs.find(r => r.id === id).name}…`;
    const model = await loadModel(`data/${id}`, (got, total) => {
      prog.value = total ? got / total : 0.5;
      progTxt.textContent = `Weights ${(got / 1e6).toFixed(1)} MB${total ? ' of ' + (total / 1e6).toFixed(1) + ' MB' : ''}`;
    });
    const evalj = await getJSON(`data/${id}/eval.json`);
    state.cache[id] = { model, eval: evalj };
    $('#loading').style.opacity = 0;
    setTimeout(() => { $('#loading').style.display = 'none'; }, 500);
  }
  return state.cache[id];
}

// ---------------------------------------------------------------- 3D setup
const stage = $('#stage');
const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
renderer.setClearColor(0x0b1433);
stage.prepend(renderer.domElement);
const canvas = renderer.domElement;

const labelBox = name => { const d = document.createElement('div'); d.style.cssText = 'position:absolute;inset:0'; $('#labels').append(d); return d; };
const views = {
  network: new NetworkView(canvas, labelBox('network')),
  landscape: new LandscapeView(canvas, labelBox('landscape')),
  space: new SpaceView(canvas, labelBox('space'))
};

function size() {
  const w = stage.clientWidth, h = stage.clientHeight;
  renderer.setSize(w, h, false);
  for (const v of Object.values(views)) { v.camera.aspect = w / h; v.camera.updateProjectionMatrix(); }
}
new ResizeObserver(size).observe(stage);

// Node-and-edge view (2D canvas over the stage).
const neurons = new NeuronView(stage);
neurons.onPickClass = k => { state.camClass = k; renderPrediction(); };
neurons.tip = (hit, e) => {
  if (!hit) { tip.style.display = 'none'; return; }
  const nd = hit.node, parts = [];
  if (nd.img) { const c = document.createElement('canvas'); c.width = nd.img.width; c.height = nd.img.height; c.getContext('2d').drawImage(nd.img, 0, 0); parts.push(c); }
  const t = document.createElement('div');
  t.innerHTML = '<b></b><br><span></span>';
  t.firstChild.textContent = nd.out ? `${nd.name}: ${(nd.p * 100).toFixed(1)}%` : nd.name;
  t.lastChild.textContent = nd.out ? 'Click to trace the evidence for this class'
    : nd.feature ? `value ${nd.val.toFixed(2)} · lines show its push on each class`
    : `mean activation ${(nd.act * 100).toFixed(0)}% of this layer's strongest`;
  parts.push(t);
  tip.replaceChildren(...parts); tip.style.display = 'block';
  tip.style.left = Math.min(innerWidth - 250, e.clientX + 14) + 'px';
  tip.style.top = Math.min(innerHeight - 200, e.clientY + 14) + 'px';
};
// Curves or straight lines in the Neurons view, remembered per browser.
function setEdgeMode(m) {
  neurons.straight = m === 'straight';
  document.querySelectorAll('#edgeMode button').forEach(b => b.setAttribute('aria-pressed', b.dataset.m === m));
  try { localStorage.setItem('edgeMode', m); } catch {}
}
$('#edgeMode').addEventListener('click', e => { const b = e.target.closest('button'); if (b) setEdgeMode(b.dataset.m); });
try { setEdgeMode(localStorage.getItem('edgeMode') || 'curves'); } catch { setEdgeMode('curves'); }
function syncNeurons() { if (state.result) neurons.set(state.model, state.result, state.rgba, CLASSES, state.camClass); }

let last = performance.now();
renderer.setAnimationLoop(now => {
  const dt = Math.min(0.05, (now - last) / 1000); last = now;
  if (state.view === 'neurons') { neurons.update(dt); return; }
  const v = views[state.view];
  if (!v) return;
  v.update(dt, stage.clientWidth, stage.clientHeight);
  renderer.render(v.scene, v.camera);
});

// ---------------------------------------------------------------- pointer
const tip = $('#tip');
function ndc(e) {
  const r = canvas.getBoundingClientRect();
  return new THREE.Vector2(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1);
}
let down = null;
canvas.addEventListener('pointerdown', e => { down = [e.clientX, e.clientY]; });
canvas.addEventListener('pointermove', e => {
  const v = views[state.view];
  const html = v.hoverAt?.(ndc(e), state);
  if (html) {
    tip.replaceChildren(...html);
    tip.style.display = 'block';
    tip.style.left = Math.min(innerWidth - 250, e.clientX + 14) + 'px';
    tip.style.top = Math.min(innerHeight - 200, e.clientY + 14) + 'px';
  } else tip.style.display = 'none';
});
canvas.addEventListener('pointerleave', () => { tip.style.display = 'none'; views.network.setHover(null); });
canvas.addEventListener('pointerup', e => {
  if (!down || Math.hypot(e.clientX - down[0], e.clientY - down[1]) > 5) return;
  views[state.view].clickAt?.(ndc(e), state);
});

// Network hover/click
views.network.hoverAt = p => {
  const h = views.network.pick(p);
  views.network.setHover(h);
  if (!h || !state.result) return null;
  const L = views.network.layers[h.layer], t = L.values;
  const cv = document.createElement('canvas'); cv.width = t.w; cv.height = t.h;
  const max = robustMax(t.data);
  paintMap(cv.getContext('2d'), t.data, t.h, t.w, h.ch * t.h * t.w, max);
  let mean = 0, peak = 0;
  for (let i = 0; i < t.h * t.w; i++) { const v = t.data[h.ch * t.h * t.w + i]; mean += v; peak = Math.max(peak, v); }
  mean /= t.h * t.w;
  const txt = document.createElement('div');
  txt.innerHTML = L.vector
    ? `<b>${esc(L.name)}</b><br>${t.h * t.w} numbers the classifier reads`
    : `<b>${esc(L.name)} · channel ${h.ch}</b><br>${t.h}×${t.w} map · mean ${mean.toFixed(2)} · peak ${peak.toFixed(2)}`;
  return [cv, txt];
};
views.network.clickAt = p => {
  const h = views.network.pick(p);
  if (!h) return;
  selectLayer(h.layer === views.network.selected ? h.layer : h.layer, h.ch);
};

// ---------------------------------------------------------------- network panel
function setModelButtons() {
  $('#models').innerHTML = runs.map(r =>
    `<button data-run="${esc(r.id)}" aria-pressed="${r.id === state.run}" title="${esc(r.name)} · ${r.test_accuracy.toFixed(2)}% test">${esc(r.arch === 'ResidualCNN' ? 'ResNet' : 'Baseline')} ${r.test_accuracy.toFixed(2)}%</button>`
  ).join('');
}
$('#models').addEventListener('click', e => {
  const b = e.target.closest('button'); if (b) switchRun(b.dataset.run);
});

function buildGallery() {
  const ev = state.cache[state.run].eval;
  const rows = Math.ceil(gallery.count / gallery.cols);
  $('#gal').innerHTML = gallery.labels.map((y, k) => {
    const r = Math.floor(k / gallery.cols), c = k % gallery.cols;
    const wrong = ev.gallery_pred[k] !== y;
    return `<button data-k="${k}" class="${wrong ? 'x' : ''}${k === state.galIndex ? ' cur' : ''}" aria-label="${CLASSES[y]}" style="background-size:${gallery.cols * 100}% ${rows * 100}%;background-position:${c / (gallery.cols - 1) * 100}% ${r / (rows - 1) * 100}%"></button>`;
  }).join('');
  const wrong = gallery.labels.filter((y, k) => ev.gallery_pred[k] !== y).length;
  $('#galNote').textContent = `${gallery.count} test images. Red dot: this model gets it wrong (${wrong}).`;
}
$('#gal').addEventListener('click', e => {
  const b = e.target.closest('button'); if (b) pickGallery(+b.dataset.k);
});

function pickGallery(k) {
  state.galIndex = k;
  document.querySelectorAll('#gal .cur').forEach(b => b.classList.remove('cur'));
  $(`#gal [data-k="${k}"]`)?.classList.add('cur');
  runImage(galleryRGBA(k), gallery.labels[k]);
}

$('#rnd').onclick = () => pickGallery(Math.floor(Math.random() * gallery.count));
$('#miss').onclick = () => {
  const ev = state.cache[state.run].eval;
  const wrong = gallery.labels.map((y, k) => ev.gallery_pred[k] !== y ? k : -1).filter(k => k >= 0);
  pickGallery(wrong[Math.floor(Math.random() * wrong.length)]);
};

function runImage(rgba, truth = null, replay = true) {
  state.rgba = rgba; state.truth = truth;
  const res = state.model.run(state.model.preprocess(rgba));
  state.result = res;
  if (state.camClass >= 0 && replay) state.camClass = -1;
  views.network.setImage(rgba);
  views.network.setResult(res, state.model.meta, replay);
  renderPrediction();
  renderFmaps();
}

function renderPrediction() {
  const res = state.result, p = res.probs;
  const top = p.indexOf(Math.max(...p));
  $('#predName').textContent = CLASSES[top][0].toUpperCase() + CLASSES[top].slice(1);
  $('#predConf').textContent = (p[top] * 100).toFixed(1) + '%';
  const chip = $('#predChip');
  if (state.truth == null) { chip.innerHTML = ''; }
  else {
    const ok = state.truth === top;
    chip.innerHTML = `<span class="chip ${ok ? 'ok' : 'bad'}">${ok ? 'Correct' : 'Wrong · it is a ' + esc(CLASSES[state.truth])}</span>`;
  }
  $('#predMeta').textContent = `${state.model.meta.name} · ran in your browser in ${res.ms.toFixed(0)} ms`;
  const order = [...p.keys()].sort((a, b) => p[b] - p[a]);
  const camK = state.camClass >= 0 ? state.camClass : top;
  $('#probs').innerHTML = order.map(k =>
    `<div class="bar${k === top ? ' top' : ''}${k === camK ? ' cam' : ''}" data-k="${k}" role="button" tabindex="0"><span>${CLASSES[k]}</span><s style="width:${Math.max(0.5, p[k] * 100)}%"></s><em>${(p[k] * 100).toFixed(1)}%</em></div>`
  ).join('');
  drawCam(camK);
  syncNeurons();
}
$('#probs').addEventListener('click', e => {
  const b = e.target.closest('.bar'); if (!b) return;
  state.camClass = +b.dataset.k; renderPrediction();
});
$('#probs').addEventListener('keydown', e => {
  if (e.key === 'Enter' && e.target.dataset.k) { state.camClass = +e.target.dataset.k; renderPrediction(); }
});

function drawCam(k) {
  const res = state.result;
  const inCtx = $('#inCv').getContext('2d');
  inCtx.putImageData(new ImageData(new Uint8ClampedArray(state.rgba), 32, 32), 0, 0);
  const cv = $('#camCv'), ctx = cv.getContext('2d'), S = cv.width, n = res.camSize;
  const m = res.cam[k];
  let max = 0; for (const v of m) max = Math.max(max, v);
  // Bilinear upsample of the ReLU'd map.
  const img = ctx.createImageData(S, S);
  const src = document.createElement('canvas'); src.width = src.height = 32;
  src.getContext('2d').putImageData(new ImageData(new Uint8ClampedArray(state.rgba), 32, 32), 0, 0);
  ctx.imageSmoothingEnabled = false; ctx.drawImage(src, 0, 0, S, S);
  const base = ctx.getImageData(0, 0, S, S).data;
  for (let y = 0; y < S; y++) for (let x = 0; x < S; x++) {
    const fx = Math.min(n - 1.001, Math.max(0, (x + 0.5) / S * n - 0.5)), fy = Math.min(n - 1.001, Math.max(0, (y + 0.5) / S * n - 0.5));
    const x0 = Math.floor(fx), y0 = Math.floor(fy), ax = fx - x0, ay = fy - y0;
    const g = (r, c) => Math.max(0, m[r * n + c]);
    const v = (g(y0, x0) * (1 - ax) + g(y0, x0 + 1) * ax) * (1 - ay) + (g(y0 + 1, x0) * (1 - ax) + g(y0 + 1, x0 + 1) * ax) * ay;
    const t = max > 0 ? v / max : 0, [r, gg, b] = cmap(t), a = 0.15 + 0.7 * t, i = (y * S + x) * 4;
    const gray = (base[i] + base[i + 1] + base[i + 2]) / 3;
    img.data[i] = gray * (1 - a) + r * a; img.data[i + 1] = gray * (1 - a) + gg * a; img.data[i + 2] = gray * (1 - a) + b * a; img.data[i + 3] = 255;
  }
  ctx.putImageData(img, 0, 0);
  $('#camCap').textContent = `Evidence for “${CLASSES[k]}”`;
}

function selectLayer(i, ch = -1) {
  views.network.setSelected(i);
  state.fmCh = ch;
  renderFmaps();
}

function renderFmaps() {
  const v = views.network, L = v.layers?.[v.selected];
  if (!L || !L.values) return;
  const t = L.values;
  $('#fmTitle').textContent = L.vector ? 'Feature vector' : `Feature maps · ${L.name} (${t.c} × ${t.h} × ${t.w})`;
  const box = $('#fmaps');
  const n = L.vector ? 1 : t.c;
  const cols = n <= 32 ? 8 : n <= 64 ? 8 : n <= 128 ? 12 : 16;
  box.style.gridTemplateColumns = `repeat(${L.vector ? 1 : cols}, minmax(0,1fr))`;
  box.innerHTML = '';
  const max = robustMax(t.data);
  for (let c = 0; c < n; c++) {
    const cv = document.createElement('canvas');
    cv.width = t.w; cv.height = t.h;
    if (L.vector) cv.style.aspectRatio = `${t.w}/${t.h}`;
    cv.dataset.c = c;
    if (c === state.fmCh) cv.className = 'sel';
    paintMap(cv.getContext('2d'), t.data, t.h, t.w, c * t.h * t.w, max);
    box.append(cv);
  }
}
$('#fmaps').addEventListener('pointerover', e => {
  const c = e.target.dataset?.c; if (c == null) return;
  views.network.setHover({ layer: views.network.selected, ch: +c });
});
$('#fmaps').addEventListener('pointerleave', () => views.network.setHover(null));

$('#explode').oninput = e => { views.network.explode = +e.target.value; };
$('#spin').onclick = e => {
  const on = !views.network.sway;
  views.network.sway = on;
  views.landscape.controls.autoRotate = views.space.controls.autoRotate = on;
  e.target.classList.toggle('on', on);
};
$('#replay').onclick = () => views.network.replay();

// Upload: centre crop, resize to 32x32.
$('#file').onchange = async e => {
  const f = e.target.files[0]; if (!f) return;
  const bmp = await createImageBitmap(f);
  const s = Math.min(bmp.width, bmp.height);
  const c = document.createElement('canvas'); c.width = c.height = 32;
  const x = c.getContext('2d'); x.imageSmoothingQuality = 'high';
  x.drawImage(bmp, (bmp.width - s) / 2, (bmp.height - s) / 2, s, s, 0, 0, 32, 32);
  state.galIndex = -1;
  runImage(x.getImageData(0, 0, 32, 32).data, null);
  e.target.value = '';
};

// Draw mode.
const draw = $('#draw'), dctx = draw.getContext('2d');
let drawing = false, pending = false;
function clearDraw() { dctx.fillStyle = '#5a7a9a'; dctx.fillRect(0, 0, 256, 256); dctx.fillStyle = '#2d6b2a'; dctx.fillRect(0, 170, 256, 86); }
$('#drawBtn').onclick = e => {
  const on = draw.style.display !== 'block';
  draw.style.display = on ? 'block' : 'none';
  $('#drawRow').style.display = on ? 'flex' : 'none';
  e.target.classList.toggle('on', on);
  if (on && !draw.dataset.init) { draw.dataset.init = 1; clearDraw(); runDraw(); }
};
$('#clr').onclick = () => { clearDraw(); runDraw(); };
function runDraw() {
  const c = document.createElement('canvas'); c.width = c.height = 32;
  const x = c.getContext('2d'); x.imageSmoothingQuality = 'high'; x.drawImage(draw, 0, 0, 32, 32);
  runImage(x.getImageData(0, 0, 32, 32).data, null, false);
}
function stroke(e) {
  const r = draw.getBoundingClientRect();
  const x = (e.clientX - r.left) / r.width * 256, y = (e.clientY - r.top) / r.height * 256;
  dctx.fillStyle = $('#ink').value;
  dctx.beginPath(); dctx.arc(x, y, 14, 0, Math.PI * 2); dctx.fill();
  if (!pending) { pending = true; requestAnimationFrame(() => { pending = false; runDraw(); }); }
}
draw.addEventListener('pointerdown', e => { drawing = true; draw.setPointerCapture(e.pointerId); stroke(e); });
draw.addEventListener('pointermove', e => { if (drawing) stroke(e); });
draw.addEventListener('pointerup', () => { drawing = false; views.network.replay(); });

// ---------------------------------------------------------------- views
async function switchRun(id) {
  const { model } = await loadRun(id);
  state.run = id; state.model = model;
  setModelButtons();
  buildGallery();
  const first = model.run(model.preprocess(galleryRGBA(0)));
  const keep = views.network.selected;
  views.network.build(model.meta, first);
  views.network.setSelected(Math.min(keep, views.network.layers.length - 1));
  if (state.rgba) runImage(state.rgba, state.truth);
  else pickGallery(0);
  const info = runs.find(r => r.id === id);
  if (info.has_landscape) views.landscape.load(await getJSON(`data/${id}/landscape.json`), state.cache[id].eval);
  if (info.has_embedding) views.space.load(await getJSON(`data/${id}/embedding.json`), gallery, state.cache[id].eval, CLASSES, atlasCtx);
  if (state.view === 'results') showResults();
}

async function showResults() {
  for (const r of runs) if (!state.cache[r.id]) state.cache[r.id] = { eval: await getJSON(`data/${r.id}/eval.json`) };
  renderResults($('#results'), runs.map(r => state.cache[r.id].eval), state.run, gallery, CLASSES);
}

const hints = {
  network: 'Drag to orbit, scroll to zoom. <b>Every glowing slice is one feature map</b> computed live for this image. Click a layer to fan it out.',
  landscape: 'Drag to orbit. The surface is the loss around the trained weights; the line is the route training took to get there.',
  space: 'Drag to orbit. Press <b>Play training</b> to watch the classes separate.',
  neurons: '<b>Each circle is one channel</b> with its real feature map inside. Lines show how much of this image\'s signal flows on; the last layer shows exact pushes for (yellow) and against (blue) each class. Click a class to trace it.',
  results: ''
};

function setView(v) {
  state.view = v;
  document.querySelectorAll('#tabs button').forEach(b => b.setAttribute('aria-selected', b.dataset.view === v));
  const pv = v === 'neurons' ? 'network' : v;
  document.querySelectorAll('#panel section').forEach(s => s.classList.toggle('on', s.dataset.panel === pv));
  for (const [k, view] of Object.entries(views)) view.activate(k === v);
  neurons.activate(v === 'neurons');
  $('#edgeMode').style.display = v === 'neurons' ? 'flex' : 'none';
  renderer.domElement.style.visibility = v === 'neurons' ? 'hidden' : '';
  $('#results').classList.toggle('on', v === 'results');
  stage.style.visibility = v === 'results' ? 'hidden' : '';
  $('#legend').style.display = v === 'network' ? '' : 'none';
  $('#hint').style.zIndex = 1; $('#legend').style.zIndex = 1;
  $('#hint').innerHTML = hints[v];
  tip.style.display = 'none';
  if (v === 'results') showResults();
  if (location.hash.slice(1) !== v) history.replaceState(null, '', '#' + v);
}
$('#tabs').addEventListener('click', e => { const b = e.target.closest('button'); if (b) setView(b.dataset.view); });
addEventListener('hashchange', () => { const h = location.hash.slice(1); if (h in hints) setView(h); });

// Results page model switch also comes through here.
document.addEventListener('pick-run', e => switchRun(e.detail));

window.__lab = { views, state, renderer, neurons, step(dt) { const v = views[state.view]; v.update(dt, stage.clientWidth, stage.clientHeight); renderer.render(v.scene, v.camera); } };
size();
await switchRun(runs[0].id);
const h = location.hash.slice(1);
setView(h in hints ? h : 'network');
