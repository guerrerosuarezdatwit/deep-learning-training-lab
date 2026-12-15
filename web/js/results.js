// Results page: headline, key figures, curves, per-class, confusion, calibration.
const esc = s => String(s).replace(/[&<>"']/g, c => `&#${c.charCodeAt(0)};`);
const SERIES = ['#338ced', '#e76624'];
const short = e => e.name.startsWith('Residual') ? 'ResNet' : 'Baseline';

function lineChart(el, series, { key, label, fmt, yMin, yMax }) {
  // series: [{name,color,pts:[[x,y]]}]
  const draw = () => {
    const W = el.clientWidth, H = 230, m = { l: 44, r: 12, t: 10, b: 30 };
    const xs = series.flatMap(s => s.pts.map(p => p[0])), ys = series.flatMap(s => s.pts.map(p => p[1]));
    const x0 = Math.min(...xs), x1 = Math.max(...xs);
    const raw0 = yMin ?? Math.min(...ys), raw1 = yMax ?? Math.max(...ys);
    const mag = 10 ** Math.floor(Math.log10((raw1 - raw0) / 4));
    const step = [1, 2, 2.5, 5, 10].map(k => k * mag).find(k => (raw1 - raw0) / k <= 5);
    const y0 = Math.floor(raw0 / step) * step, y1 = Math.ceil(raw1 / step) * step;
    const X = x => m.l + (x - x0) / (x1 - x0) * (W - m.l - m.r);
    const Y = y => m.t + (1 - (y - y0) / (y1 - y0)) * (H - m.t - m.b);
    const yt = []; for (let v = y0; v <= y1 + step / 2; v += step) yt.push(v);
    const xt = Array.from({ length: 6 }, (_, i) => Math.round(x0 + (x1 - x0) * i / 5));
    el.innerHTML = `<svg viewBox="0 0 ${W} ${H}" height="${H}" role="img" aria-label="${esc(label)}">
      ${yt.map(v => `<line x1="${m.l}" x2="${W - m.r}" y1="${Y(v)}" y2="${Y(v)}" stroke="#26336a"/><text x="${m.l - 6}" y="${Y(v) + 4}" text-anchor="end" fill="#9ca8d8" font-size="11">${fmt(v)}</text>`).join('')}
      ${xt.map(v => `<text x="${X(v)}" y="${H - 10}" text-anchor="middle" fill="#9ca8d8" font-size="11">${v}</text>`).join('')}
      <text x="${W - m.r}" y="${H - 10}" text-anchor="end" fill="#9ca8d8" font-size="11" dx="0" dy="0"></text>
      ${series.map(s => `<polyline fill="none" stroke="${s.color}" stroke-width="2" stroke-linejoin="round" points="${s.pts.map(p => `${X(p[0])},${Y(p[1])}`).join(' ')}"/>`).join('')}
      <g class="hov" style="display:none"><line y1="${m.t}" y2="${H - m.b}" stroke="#eef1ff55"/>${series.map(s => `<circle r="4" fill="${s.color}" stroke="#0f1a40" stroke-width="2"/>`).join('')}</g>
      <rect x="${m.l}" y="${m.t}" width="${W - m.l - m.r}" height="${H - m.t - m.b}" fill="transparent"/>
    </svg><div class="ttip" style="position:absolute;display:none;background:#0a1230ee;border:1px solid #26336a;border-radius:8px;padding:6px 8px;font-size:12px;pointer-events:none"></div>`;
    const svg = el.querySelector('svg'), g = svg.querySelector('.hov'), tt = el.querySelector('.ttip');
    svg.addEventListener('pointermove', e => {
      const r = svg.getBoundingClientRect(), px = (e.clientX - r.left) * W / r.width;
      const x = Math.round(x0 + (px - m.l) / (W - m.l - m.r) * (x1 - x0));
      g.style.display = ''; g.querySelector('line').setAttribute('x1', X(x)); g.querySelector('line').setAttribute('x2', X(x));
      const rows = [];
      series.forEach((s, i) => {
        const p = s.pts.find(q => q[0] === x), c = g.querySelectorAll('circle')[i];
        if (p) { c.style.display = ''; c.setAttribute('cx', X(p[0])); c.setAttribute('cy', Y(p[1])); rows.push(`${esc(s.name)}: <b>${fmt(p[1])}</b>`); }
        else c.style.display = 'none';
      });
      tt.innerHTML = `Epoch ${x}<br>${rows.join('<br>')}`;
      tt.style.display = 'block'; tt.style.left = Math.min(W - 150, X(x) + 10) + 'px'; tt.style.top = '10px';
    });
    svg.addEventListener('pointerleave', () => { g.style.display = 'none'; tt.style.display = 'none'; });
  };
  el.style.position = 'relative';
  const ro = new ResizeObserver(draw); ro.observe(el);
}

export function renderResults(root, evals, currentId, gallery, CLASSES) {
  evals = [...evals].sort((a, b) => a.test.accuracy - b.test.accuracy);
  const cur = evals.find(e => e.id === currentId) || evals[evals.length - 1];
  const best = evals[evals.length - 1], base = evals[0];
  const gain = best.test.accuracy - base.test.accuracy;
  const errCut = (1 - (100 - best.test.accuracy) / (100 - base.test.accuracy)) * 100;
  const headline = evals.length > 1
    ? `The residual network gets ${best.test.accuracy.toFixed(2)}% of unseen test images right, ${gain.toFixed(1)} points above the baseline: ${errCut.toFixed(0)}% fewer mistakes.`
    : `${best.name} gets ${best.test.accuracy.toFixed(2)}% of unseen test images right.`;

  const fig = (v, l, cls = '') => `<div class="fig"><b class="${cls}">${v}</b><span>${l}</span></div>`;
  const secs = s => s == null ? '—' : s > 90 ? `${(s / 60).toFixed(1)} min` : `${s.toFixed(0)} s`;

  root.innerHTML = `
    <h2>${esc(headline)}</h2>
    <p class="sub">CIFAR-10, 10,000 held-out test images. Checkpoint for each model chosen by lowest validation loss; the test set was only used once, here.</p>
    <div class="figs">
      ${evals.map((e, i) => fig(e.test.accuracy.toFixed(2) + '%', `${esc(short(e))} test accuracy`, i === evals.length - 1 && evals.length > 1 ? 'up' : '')).join('')}
      ${evals.map(e => fig((e.params / 1e6).toFixed(2) + 'M', `${esc(short(e))} parameters`)).join('')}
      ${evals.map(e => fig(e.test.ece.toFixed(3), `${esc(short(e))} calibration error (ECE)`)).join('')}
      ${evals.map(e => fig(secs(e.training_seconds), `${esc(short(e))} training time · ${esc(e.config.gpu || '')}`)).join('')}
    </div>
    <div class="keyrow">${evals.map((e, i) => `<span><i style="background:${SERIES[i]}"></i>${esc(e.name)}</span>`).join('')}</div>
    <div class="grid2" style="margin-top:10px">
      <div class="card"><h4>Validation accuracy climbs, then plateaus</h4><p>Accuracy on the 5,000 held-out validation images after each epoch.</p><div id="cAcc"></div></div>
      <div class="card"><h4>Validation loss</h4><p>Cross-entropy on the same images. The baseline starts overfitting where the curve turns up.</p><div id="cLoss"></div></div>
    </div>

    <h3>Which classes are hard</h3>
    <p class="sub">Test accuracy per class. Cats, dogs and birds stay the hardest for both models.</p>
    <div class="card" id="perClass"></div>

    <div class="grid2" style="margin-top:22px">
      <div class="card">
        <h4>Confusion matrix · ${esc(cur.name)}</h4>
        <p>Rows: true class. Columns: predicted. Click a cell to see gallery images with that mix-up.</p>
        <div id="cm"></div><div id="cmEx"></div><p id="cmTxt" class="note" style="margin-top:6px"></p>
      </div>
      <div class="card">
        <h4>Is the confidence honest?</h4>
        <p>Accuracy within each confidence bin. On the diagonal the model is exactly as sure as it should be; above it, it is right more often than it claims (under-confident, typical with label smoothing).</p>
        <div id="rel"></div>
        <div class="keyrow">${evals.map((e, i) => `<span><i style="background:${SERIES[i]}"></i>${esc(short(e))} · ECE ${e.test.ece.toFixed(3)}</span>`).join('')}</div>
      </div>
    </div>

    <h3>Training recipe</h3>
    <div class="card scroll"><table>
      <tr><th></th>${evals.map(e => `<th>${esc(short(e))}</th>`).join('')}</tr>
      ${[['Optimizer', e => e.config.optimizer + (e.config.nesterov ? ' (Nesterov)' : '')], ['Peak learning rate', e => e.config.learning_rate],
         ['Schedule', e => e.config.scheduler || 'constant'], ['Weight decay', e => e.config.weight_decay ?? 0],
         ['Label smoothing', e => e.config.label_smoothing ?? 0], ['Batch size', e => e.config.batch_size],
         ['Epochs', e => e.config.epochs], ['Selected epoch', e => e.best_epoch], ['Mixed precision', e => e.config.amp ? 'yes' : 'no'],
         ['Test loss', e => e.test.loss.toFixed(4)]]
        .map(([l, f]) => `<tr><td>${l}</td>${evals.map(e => `<td>${esc(f(e))}</td>`).join('')}</tr>`).join('')}
    </table></div>
    <p class="note" style="margin-top:28px">Built from the repository's own checkpoints by <code>scripts/export_web.py</code>. Every prediction in this lab is computed live in your browser.</p>`;

  lineChart(root.querySelector('#cAcc'), evals.map((e, i) => ({ name: short(e), color: SERIES[i], pts: e.history.map(h => [h.epoch, h.val_accuracy]) })),
    { label: 'Validation accuracy by epoch', fmt: v => v.toFixed(0) + '%' });
  lineChart(root.querySelector('#cLoss'), evals.map((e, i) => ({ name: short(e), color: SERIES[i], pts: e.history.map(h => [h.epoch, h.val_loss]) })),
    { label: 'Validation loss by epoch', fmt: v => v.toFixed(2) });

  // Per-class rows: one row per class, a bar per model.
  root.querySelector('#perClass').innerHTML = CLASSES.map((c, k) => `
    <div style="display:grid;grid-template-columns:90px 1fr;gap:10px;align-items:center;margin:5px 0">
      <span style="font-size:13px">${c}</span>
      <div>${evals.map((e, i) => `<div style="display:flex;align-items:center;gap:8px;margin:2px 0" title="${esc(short(e))}: ${e.per_class[k].toFixed(1)}%">
        <span style="height:9px;width:${e.per_class[k]}%;background:${SERIES[i]};border-radius:0 4px 4px 0"></span>
        <span style="font-size:12px;color:#9ca8d8;font-variant-numeric:tabular-nums">${e.per_class[k].toFixed(1)}%</span></div>`).join('')}</div>
    </div>`).join('');

  // Confusion matrix (sequential blue on navy, log-ish scale for off-diagonal).
  const cm = cur.confusion, maxOff = Math.max(...cm.flatMap((r, i) => r.filter((_, j) => j !== i)));
  const cell = (v, i, j) => {
    const t = i === j ? 1 : Math.sqrt(v / maxOff) * 0.8;
    const bg = i === j ? '#3b4fd8' : `rgba(79,193,198,${t.toFixed(3)})`;
    return `<div data-i="${i}" data-j="${j}" title="${CLASSES[i]} → ${CLASSES[j]}: ${v}" style="background:${bg};color:${t > 0.45 ? '#0b1433' : '#eef1ff'}">${v}</div>`;
  };
  const cmEl = root.querySelector('#cm');
  cmEl.innerHTML = '<div class="h"></div>' + CLASSES.map(c => `<div class="c">${c}</div>`).join('') +
    cm.map((row, i) => `<div class="h">${CLASSES[i]}</div>` + row.map((v, j) => cell(v, i, j)).join('')).join('');
  const rows = Math.ceil(gallery.count / gallery.cols);
  cmEl.addEventListener('click', e => {
    const d = e.target.closest('[data-i]'); if (!d) return;
    const i = +d.dataset.i, j = +d.dataset.j;
    const ks = gallery.labels.map((y, k) => y === i && cur.gallery_pred[k] === j ? k : -1).filter(k => k >= 0).slice(0, 24);
    root.querySelector('#cmEx').innerHTML = ks.map(k => {
      const r = Math.floor(k / gallery.cols), c = k % gallery.cols;
      return `<span title="${(cur.gallery_conf[k] * 100).toFixed(0)}% sure" style="background-size:${gallery.cols * 100}% ${rows * 100}%;background-position:${c / (gallery.cols - 1) * 100}% ${r / (rows - 1) * 100}%"></span>`;
    }).join('');
    root.querySelector('#cmTxt').textContent = `${cm[i][j]} test images of a ${CLASSES[i]} were labelled ${CLASSES[j]}. Showing ${ks.length} from the gallery.`;
  });

  // Reliability diagram (dots per bin, one series per model).
  const rel = root.querySelector('#rel');
  const drawRel = () => {
    const W = rel.clientWidth, H = Math.min(300, W * 0.8), m = { l: 40, r: 10, t: 10, b: 30 };
    const X = v => m.l + v * (W - m.l - m.r), Y = v => m.t + (1 - v) * (H - m.t - m.b);
    rel.innerHTML = `<svg viewBox="0 0 ${W} ${H}" height="${H}" role="img" aria-label="Reliability diagram">
      ${[0, .25, .5, .75, 1].map(v => `<line x1="${m.l}" x2="${W - m.r}" y1="${Y(v)}" y2="${Y(v)}" stroke="#26336a"/><text x="${m.l - 6}" y="${Y(v) + 4}" text-anchor="end" fill="#9ca8d8" font-size="11">${v * 100}%</text><text x="${X(v)}" y="${H - 10}" text-anchor="middle" fill="#9ca8d8" font-size="11">${v * 100}%</text>`).join('')}
      <line x1="${X(0)}" y1="${Y(0)}" x2="${X(1)}" y2="${Y(1)}" stroke="#eef1ff66" stroke-dasharray="4 4"/>
      ${evals.map((e, i) => `<polyline fill="none" stroke="${SERIES[i]}" stroke-width="2" points="${e.reliability.map(b => `${X(b.conf)},${Y(b.acc)}`).join(' ')}"/>` +
        e.reliability.map(b => `<circle cx="${X(b.conf)}" cy="${Y(b.acc)}" r="${Math.max(4, Math.min(9, Math.sqrt(b.n) / 6))}" fill="${SERIES[i]}" stroke="#0f1a40" stroke-width="2"><title>${esc(short(e))}: confidence ${(b.conf * 100).toFixed(0)}%, accuracy ${(b.acc * 100).toFixed(0)}%, ${b.n} images</title></circle>`).join('')).join('')}
      <text x="${W - m.r}" y="${H - m.b - 6}" text-anchor="end" fill="#9ca8d8" font-size="11">confidence →</text>
    </svg>`;
  };
  new ResizeObserver(drawRel).observe(rel);
}
