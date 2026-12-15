// Tiny CNN inference engine written from scratch for this lab.
// Runs the exported op list (conv / relu / maxpool / residual / head)
// on a single 3x32x32 image and returns every tapped activation, the
// logits, the softmax and class activation maps. No dependencies.

const F16 = (() => {
  // Lookup table: every float16 bit pattern -> float32.
  const t = new Float32Array(65536);
  for (let h = 0; h < 65536; h++) {
    const s = h & 0x8000 ? -1 : 1, e = (h >> 10) & 0x1f, f = h & 0x3ff;
    t[h] = e === 0 ? s * 2 ** -14 * (f / 1024)
      : e === 31 ? (f ? NaN : s * Infinity)
      : s * 2 ** (e - 15) * (1 + f / 1024);
  }
  return t;
})();

export function createModel(meta, buffer) {
  const half = new Uint16Array(buffer);
  const tensors = meta.tensors.map(({ offset, shape }) => {
    const n = shape.reduce((a, b) => a * b, 1);
    const out = new Float32Array(n);
    for (let i = 0; i < n; i++) out[i] = F16[half[offset + i]];
    return out;
  });

  function conv(x, c, h, w, op) {
    const W = tensors[op.w], B = tensors[op.b], co = op.cout, hw = h * w;
    const y = new Float32Array(co * hw);
    for (let o = 0; o < co; o++) {
      const yo = o * hw;
      y.fill(B[o], yo, yo + hw);
      for (let i = 0; i < c; i++) {
        const xi = i * hw, wb = (o * c + i) * 9;
        for (let ky = 0; ky < 3; ky++) {
          const dy = ky - 1, y0 = Math.max(0, -dy), y1 = Math.min(h, h - dy);
          for (let kx = 0; kx < 3; kx++) {
            const k = W[wb + ky * 3 + kx];
            if (k === 0) continue;
            const dx = kx - 1, x0 = Math.max(0, -dx), x1 = Math.min(w, w - dx);
            for (let r = y0; r < y1; r++) {
              const yr = yo + r * w, xr = xi + (r + dy) * w + dx;
              for (let q = x0; q < x1; q++) y[yr + q] += k * x[xr + q];
            }
          }
        }
      }
    }
    return y;
  }

  function pool(x, c, h, w) {
    const h2 = h >> 1, w2 = w >> 1, y = new Float32Array(c * h2 * w2);
    for (let i = 0; i < c; i++)
      for (let r = 0; r < h2; r++)
        for (let q = 0; q < w2; q++) {
          const a = i * h * w + 2 * r * w + 2 * q;
          y[i * h2 * w2 + r * w2 + q] = Math.max(x[a], x[a + 1], x[a + w], x[a + w + 1]);
        }
    return y;
  }

  // input: Float32Array(3*32*32), already normalised (CHW).
  function run(input) {
    let x = input, c = 3, h = 32, w = 32;
    const taps = [], stack = [];
    const t0 = performance.now();
    for (const op of meta.ops) {
      if (op.op === 'conv') { x = conv(x, c, h, w, op); c = op.cout; }
      else if (op.op === 'relu') { for (let i = 0; i < x.length; i++) if (x[i] < 0) x[i] = 0; }
      else if (op.op === 'maxpool') { x = pool(x, c, h, w); h >>= 1; w >>= 1; }
      else if (op.op === 'push') stack.push(x);
      else if (op.op === 'addpop') { const s = stack.pop(); for (let i = 0; i < x.length; i++) x[i] += s[i]; }
      else if (op.op === 'tap') taps.push({ name: op.name, c, h, w, data: x.slice() });
    }

    // Head + class activation maps on the last spatial tensor.
    const hd = meta.head, Wt = tensors[hd.w], Bt = tensors[hd.b];
    const K = meta.classes.length, hw = h * w;
    const logits = new Float32Array(K), cam = [];
    if (hd.type === 'flatten_linear') {
      // logit_k = sum_{c,p} W[k, c*hw+p] x[c,p] + b_k : exact per-pixel split.
      for (let k = 0; k < K; k++) {
        const m = new Float32Array(hw); let s = Bt[k];
        for (let ch = 0; ch < c; ch++)
          for (let p = 0; p < hw; p++) {
            const v = Wt[k * c * hw + ch * hw + p] * x[ch * hw + p];
            m[p] += v; s += v;
          }
        logits[k] = s * hd.scale; cam.push(m);
      }
    } else {
      // Global max pool -> linear. CAM_k(p) = sum_c W[k,c] x[c,p].
      const pooled = new Float32Array(c);
      for (let ch = 0; ch < c; ch++) {
        let mx = -Infinity;
        for (let p = 0; p < hw; p++) mx = Math.max(mx, x[ch * hw + p]);
        pooled[ch] = mx;
      }
      for (let k = 0; k < K; k++) {
        let s = Bt[k]; const m = new Float32Array(hw);
        for (let ch = 0; ch < c; ch++) {
          const wk = Wt[k * c + ch]; s += wk * pooled[ch];
          for (let p = 0; p < hw; p++) m[p] += wk * x[ch * hw + p];
        }
        logits[k] = s * hd.scale; cam.push(m);
      }
    }
    const mx = Math.max(...logits);
    const ex = logits.map(v => Math.exp(v - mx));
    const sum = ex.reduce((a, b) => a + b, 0);
    const probs = ex.map(v => v / sum);
    return { taps, logits, probs, cam, camSize: h, ms: performance.now() - t0 };
  }

  // RGBA bytes (32x32) -> normalised CHW float input.
  function preprocess(rgba) {
    const out = new Float32Array(3 * 1024);
    for (let p = 0; p < 1024; p++)
      for (let ch = 0; ch < 3; ch++)
        out[ch * 1024 + p] = (rgba[p * 4 + ch] / 255 - meta.mean[ch]) / meta.std[ch];
    return out;
  }

  // Channel-to-channel connection strength between consecutive taps.
  // For each conv, A[o,i] = sum over the 3x3 kernel of |W[o,i]|; convs are
  // chained by matrix product, ReLU/pool keep channels one-to-one and a
  // residual block adds its identity shortcut. Result per tap t:
  // mats[t] is (channels of tap t) x (channels of tap t-1, or RGB for t=0).
  let graph = null;
  function channelGraph() {
    if (graph) return graph;
    const ident = n => { const m = new Float32Array(n * n); for (let i = 0; i < n; i++) m[i * n + i] = 1; return { m, r: n, c: n }; };
    const mul = (A, ar, ac, B) => {
      const out = new Float32Array(ar * B.c);
      for (let i = 0; i < ar; i++) for (let k = 0; k < ac; k++) {
        const a = A[i * ac + k]; if (!a) continue;
        for (let j = 0; j < B.c; j++) out[i * B.c + j] += a * B.m[k * B.c + j];
      }
      return { m: out, r: ar, c: B.c };
    };
    const mats = [], stack = [];
    let cur = ident(3);
    for (const op of meta.ops) {
      if (op.op === 'conv') {
        const W = tensors[op.w], A = new Float32Array(op.cout * op.cin);
        for (let o = 0; o < op.cout; o++) for (let i = 0; i < op.cin; i++) {
          let s = 0; for (let k = 0; k < 9; k++) s += Math.abs(W[(o * op.cin + i) * 9 + k]);
          A[o * op.cin + i] = s;
        }
        cur = mul(A, op.cout, op.cin, cur);
      } else if (op.op === 'push') stack.push(cur);
      else if (op.op === 'addpop') {
        const s = stack.pop(), m = cur.m.slice();
        // Scale the shortcut to the block's typical strength so both paths show.
        let avg = 0; for (const v of m) avg += v; avg /= m.length;
        for (let i = 0; i < m.length; i++) m[i] += s.m[i] * avg * s.r;
        cur = { m, r: cur.r, c: cur.c };
      } else if (op.op === 'tap') { mats.push(cur); cur = ident(cur.r); }
    }
    return (graph = mats);
  }

  return { meta, run, preprocess, channelGraph, head: () => ({ ...meta.head, W: tensors[meta.head.w], B: tensors[meta.head.b] }) };
}

// Base64 bytes (ASCII) -> Uint8Array, without building a giant string.
export function decodeBase64(ascii) {
  const map = new Uint8Array(128);
  'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/'.split('').forEach((c, i) => { map[c.charCodeAt(0)] = i; });
  let n = ascii.length; while (n && (ascii[n - 1] === 61 || ascii[n - 1] < 43)) n--;
  const out = new Uint8Array(Math.floor(n * 3 / 4));
  let j = 0;
  for (let i = 0; i < n; i += 4) {
    const a = map[ascii[i]], b = map[ascii[i + 1]], c = map[ascii[i + 2]] ?? 0, d = map[ascii[i + 3]] ?? 0;
    const v = (a << 18) | (b << 12) | (c << 6) | d;
    if (j < out.length) out[j++] = v >> 16;
    if (j < out.length) out[j++] = (v >> 8) & 255;
    if (j < out.length) out[j++] = v & 255;
  }
  return out;
}

export async function loadModel(base, onProgress) {
  const meta = await (await fetch(`${base}/model.json`)).json();
  const res = await fetch(`${base}/weights.b64.txt`);
  const total = +res.headers.get('Content-Length') || 0;
  const reader = res.body.getReader();
  const parts = []; let got = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    parts.push(value); got += value.length;
    onProgress?.(got, total);
  }
  const text = new Uint8Array(got); let o = 0;
  for (const p of parts) { text.set(p, o); o += p.length; }
  return createModel(meta, decodeBase64(text).buffer);
}
