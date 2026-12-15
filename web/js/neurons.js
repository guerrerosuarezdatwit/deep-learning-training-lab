// Classic node-and-edge view of the network, driven by real data.
// Node = one channel (its feature map drawn inside the circle).
// Edge = how much of this image's signal a channel sends to the next layer
// (filter weight strength x source activation). Last layer edges are exact
// logit contributions (feature value x weight), warm = for, blue = against.
import { cmap, robustMax } from './colors.js';

const SHOW = 12;

export class NeuronView {
  constructor(stage) {
    this.cv = document.createElement('canvas');
    this.cv.style.cssText = 'position:absolute;inset:0;width:100%;height:100%;display:none;touch-action:none';
    stage.append(this.cv);
    this.ctx = this.cv.getContext('2d');
    this.t = 0; this.hover = null; this.on = false;
    this.onPickClass = () => {};
    this.cv.addEventListener('pointermove', e => this.move(e));
    this.cv.addEventListener('pointerleave', () => { this.hover = null; this.tip?.(null); });
    this.cv.addEventListener('click', () => {
      if (this.hover?.col === this.cols.length - 1) this.onPickClass(this.hover.node.k);
    });
  }

  activate(on) { this.on = on; this.cv.style.display = on ? 'block' : 'none'; }

  set(model, res, rgba, classes, target) {
    this.model = model; this.res = res; this.classes = classes;
    const top = res.probs.indexOf(Math.max(...res.probs));
    this.target = target >= 0 ? target : top;
    this.build(rgba);
  }

  build(rgba) {
    const { model, res } = this;
    const mats = model.channelGraph(), head = model.head();
    const taps = res.taps, T = taps.length, last = taps[T - 1], hw = last.h * last.w;
    const mean = t => { const a = new Float32Array(t.c), n = t.h * t.w;
      for (let c = 0; c < t.c; c++) { let s = 0; for (let p = 0; p < n; p++) s += Math.max(0, t.data[c * n + p]); a[c] = s / n; } return a; };
    const acts = taps.map(mean);

    // Feature vector the classifier reads.
    let vec, featCh;
    if (head.type === 'flatten_linear') { vec = last.data; featCh = f => Math.floor(f / hw); }
    else {
      vec = new Float32Array(last.c); featCh = f => f;
      for (let c = 0; c < last.c; c++) { let m = -Infinity; for (let p = 0; p < hw; p++) m = Math.max(m, last.data[c * hw + p]); vec[c] = m; }
    }
    const K = this.classes.length, F = vec.length, k0 = this.target;
    const contrib = (k, f) => head.W[k * F + f] * vec[f] * head.scale;
    const feats = [...Array(F).keys()].sort((a, b) => Math.abs(contrib(k0, b)) - Math.abs(contrib(k0, a))).slice(0, SHOW);

    // Choose channels per tap, walking backwards from the decision.
    const chosen = new Array(T);
    const lastScore = new Float32Array(last.c);
    feats.forEach(f => { lastScore[featCh(f)] += Math.abs(contrib(k0, f)) + 1e-9; });
    chosen[T - 1] = pick(lastScore, acts[T - 1]);
    for (let t = T - 2; t >= 0; t--) {
      const M = mats[t + 1], score = new Float32Array(taps[t].c);
      for (const j of chosen[t + 1]) for (let i = 0; i < M.c; i++) score[i] += M.m[j * M.c + i] * acts[t][i];
      chosen[t] = pick(score, acts[t]);
    }

    // Columns of nodes.
    const thumbs = (t, c) => { const tp = taps[t]; return mapCanvas(tp.data, tp.h, tp.w, c * tp.h * tp.w, robustMax(tp.data)); };
    const cols = [];
    cols.push({ title: 'Input', sub: 'RGB', nodes: [0, 1, 2].map(c => ({ id: c, img: rgbCanvas(rgba, c), act: 1, name: ['Red', 'Green', 'Blue'][c] + ' channel' })) });
    const amax = acts.map(a => Math.max(1e-6, ...a));
    taps.forEach((tp, t) => cols.push({
      title: tp.name, sub: `${chosen[t].length} of ${tp.c} channels`,
      nodes: chosen[t].map(c => ({ id: c, img: thumbs(t, c), act: acts[t][c] / amax[t], name: `${tp.name} · channel ${c}`, map: [t, c] }))
    }));
    const vmax = Math.max(1e-6, ...feats.map(f => Math.abs(vec[f])));
    cols.push({
      title: head.type === 'flatten_linear' ? 'Flatten' : 'Global max pool', sub: `${SHOW} of ${F} features`,
      nodes: feats.map(f => ({ id: f, act: Math.abs(vec[f]) / vmax, feature: true,
        name: head.type === 'flatten_linear' ? `channel ${featCh(f)} at (${Math.floor((f % hw) / last.w)}, ${f % last.w})` : `channel ${f} (max)`,
        val: vec[f] }))
    });
    cols.push({ title: 'Output', sub: 'softmax', nodes: [...Array(K).keys()].map(k => ({ id: k, k, act: res.probs[k], out: true, name: this.classes[k], p: res.probs[k] })) });

    // Edges.
    const edges = [];
    const addLayer = (a, b, w) => {
      let max = 0; const tmp = [];
      cols[a].nodes.forEach((na, i) => cols[b].nodes.forEach((nb, j) => { const v = w(na, nb); if (v) { tmp.push([i, j, v]); max = Math.max(max, Math.abs(v)); } }));
      // Keep the 4 strongest inputs of every target node.
      cols[b].nodes.forEach((_, j) => tmp.filter(e => e[1] === j).sort((x, y) => Math.abs(y[2]) - Math.abs(x[2])).slice(0, 4)
        .forEach(([i, jj, v]) => edges.push({ a, i, b, j: jj, w: Math.abs(v) / max, sign: Math.sign(v) })));
    };
    for (let t = 0; t < T; t++) {
      const M = mats[t], src = t === 0 ? null : acts[t - 1];
      addLayer(t, t + 1, (na, nb) => M.m[nb.id * M.c + na.id] * (src ? src[na.id] : 1));
    }
    addLayer(T, T + 1, (na, nb) => featCh(nb.id) === na.id ? Math.abs(vec[nb.id]) + 1e-6 : 0);
    // Exact contributions to every class.
    let cmax = 0;
    feats.forEach(f => { for (let k = 0; k < K; k++) cmax = Math.max(cmax, Math.abs(contrib(k, f))); });
    cols[T + 1].nodes.forEach((n, i) => { for (let k = 0; k < K; k++) {
      const v = contrib(k, n.id); if (Math.abs(v) / cmax > 0.08) edges.push({ a: T + 1, i, b: T + 2, j: k, w: Math.abs(v) / cmax, sign: Math.sign(v), exact: true });
    } });
    this.cols = cols; this.edges = edges;
  }

  layout(W, H) {
    const n = this.cols.length, top = 132, bottom = H - (W > 700 ? 96 : 24);
    this.cols.forEach((col, ci) => {
      col.x = 60 + (W - 190) * ci / (n - 1);
      const m = col.nodes.length, gap = Math.min(56, (bottom - top) / m);
      col.r = Math.max(7, Math.min(20, gap * 0.38));
      const y0 = (top + bottom) / 2 - gap * (m - 1) / 2;
      col.nodes.forEach((nd, i) => { nd.x = col.x; nd.y = y0 + i * gap; });
    });
  }

  move(e) {
    if (!this.cols) return;
    const r = this.cv.getBoundingClientRect(), x = e.clientX - r.left, y = e.clientY - r.top;
    let hit = null;
    this.cols.forEach((col, ci) => col.nodes.forEach(nd => { if (Math.hypot(nd.x - x, nd.y - y) < col.r + 4) hit = { col: ci, node: nd }; }));
    this.hover = hit;
    this.cv.style.cursor = hit && hit.col === this.cols.length - 1 ? 'pointer' : 'default';
    this.tip?.(hit, e);
  }

  update(dt) {
    if (!this.on || !this.cols) return;
    this.t += dt;
    const dpr = Math.min(devicePixelRatio, 2), W = this.cv.clientWidth, H = this.cv.clientHeight;
    if (this.cv.width !== W * dpr || this.cv.height !== H * dpr) { this.cv.width = W * dpr; this.cv.height = H * dpr; }
    const g = this.ctx; g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.fillStyle = '#0b1433'; g.fillRect(0, 0, W, H);
    this.layout(W, H);
    const h = this.hover, cols = this.cols;
    const touches = e => !h || (e.a === h.col && cols[e.a].nodes[e.i] === h.node) || (e.b === h.col && cols[e.b].nodes[e.j] === h.node);

    // Edges (drawn under nodes), with dashes flowing left to right.
    g.lineCap = 'round';
    for (const e of this.edges) {
      const A = cols[e.a].nodes[e.i], B = cols[e.b].nodes[e.j];
      const on = touches(e), w = e.w;
      const col = e.sign < 0 ? '79,140,255' : e.exact ? '247,228,99' : '79,193,198';
      g.strokeStyle = `rgba(${col},${(on ? 0.12 + 0.75 * w : 0.035)})`;
      g.lineWidth = 0.6 + 3 * w * (on ? 1 : 0.5);
      const ax = A.x + cols[e.a].r, bx = B.x - cols[e.b].r, mx = (ax + bx) / 2;
      g.beginPath(); g.moveTo(ax, A.y);
      if (this.straight) g.lineTo(bx, B.y); else g.bezierCurveTo(mx, A.y, mx, B.y, bx, B.y);
      if (w > 0.6 && on) { g.setLineDash([3, 9]); g.lineDashOffset = -this.t * 28; } else g.setLineDash([]);
      g.stroke();
    }
    g.setLineDash([]);

    // Nodes.
    cols.forEach((col, ci) => {
      for (const nd of col.nodes) {
        const lit = !h || h.node === nd || this.edges.some(e => touches(e) && ((e.a === ci && cols[ci].nodes[e.i] === nd) || (e.b === ci && cols[ci].nodes[e.j] === nd)));
        g.globalAlpha = lit ? 1 : 0.3;
        g.save(); g.beginPath(); g.arc(nd.x, nd.y, col.r, 0, Math.PI * 2); g.closePath();
        if (nd.img) { g.clip(); g.imageSmoothingEnabled = false; g.drawImage(nd.img, nd.x - col.r, nd.y - col.r, col.r * 2, col.r * 2); }
        else { const [r, gg, b] = cmap(0.15 + 0.85 * nd.act); g.fillStyle = `rgb(${r},${gg},${b})`; g.fill(); }
        g.restore();
        g.beginPath(); g.arc(nd.x, nd.y, col.r, 0, Math.PI * 2);
        const isT = nd.out && nd.k === this.target;
        g.strokeStyle = isT ? '#f7e463' : h?.node === nd ? '#eef1ff' : 'rgba(156,168,216,.55)';
        g.lineWidth = isT || h?.node === nd ? 2.5 : 1; g.stroke();
        if (nd.out) {
          g.fillStyle = isT ? '#f7e463' : '#c9d0f0'; g.font = `${isT ? 700 : 500} 13px "Red Hat Text", sans-serif`;
          g.textAlign = 'left'; g.textBaseline = 'middle';
          g.fillText(`${nd.name}  ${(nd.p * 100).toFixed(1)}%`, nd.x + col.r + 8, nd.y);
        }
        g.globalAlpha = 1;
      }
      g.fillStyle = '#eef1ff'; g.font = '700 13px "Red Hat Display", sans-serif'; g.textAlign = 'center'; g.textBaseline = 'alphabetic';
      g.fillText(col.title, col.x, 96);
      g.fillStyle = '#9ca8d8'; g.font = '500 11px "Red Hat Text", sans-serif';
      g.fillText(col.sub, col.x, 112);
    });
  }
}

function pick(score, act) {
  const n = score.length, idx = [...Array(n).keys()];
  if (n <= SHOW) return idx;
  const s = [...score], any = s.some(v => v > 0);
  return idx.sort((a, b) => (any ? s[b] - s[a] : act[b] - act[a])).slice(0, SHOW);
}

function mapCanvas(data, h, w, off, max) {
  const c = document.createElement('canvas'); c.width = w; c.height = h;
  const x = c.getContext('2d'), img = x.createImageData(w, h);
  for (let p = 0; p < h * w; p++) { const [r, g, b] = cmap(data[off + p] / max); img.data.set([r, g, b, 255], p * 4); }
  x.putImageData(img, 0, 0); return c;
}

function rgbCanvas(rgba, ch) {
  const c = document.createElement('canvas'); c.width = c.height = 32;
  const x = c.getContext('2d'), img = x.createImageData(32, 32);
  for (let p = 0; p < 1024; p++) { const v = rgba[p * 4 + ch]; img.data.set([ch === 0 ? v : v * 0.25, ch === 1 ? v : v * 0.25, ch === 2 ? v : v * 0.25, 255], p * 4); }
  x.putImageData(img, 0, 0); return c;
}
