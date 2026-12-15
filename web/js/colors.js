// Shared colour scales.
// Activation scale: navy ground -> blue -> teal -> yellow -> red.
export const STOPS = [
  [0.00, [0x0b, 0x14, 0x33]],
  [0.22, [0x3b, 0x4f, 0xd8]],
  [0.50, [0x4f, 0xc1, 0xc6]],
  [0.78, [0xf7, 0xe4, 0x63]],
  [1.00, [0xe8, 0x45, 0x2c]]
];

export function cmap(v) {
  v = Math.min(1, Math.max(0, v));
  for (let i = 1; i < STOPS.length; i++) {
    const [b, cb] = STOPS[i];
    if (v <= b) {
      const [a, ca] = STOPS[i - 1], t = (v - a) / (b - a);
      return ca.map((c, k) => Math.round(c + (cb[k] - c) * t));
    }
  }
  return STOPS[STOPS.length - 1][1];
}

// Same scale as a GLSL function.
export const GLSL_CMAP = `
vec3 cmap(float v){
  v = clamp(v, 0.0, 1.0);
  vec3 c0 = vec3(0.043,0.078,0.2), c1 = vec3(0.231,0.31,0.847), c2 = vec3(0.31,0.757,0.776),
       c3 = vec3(0.969,0.894,0.388), c4 = vec3(0.91,0.271,0.173);
  if (v < 0.22) return mix(c0, c1, v / 0.22);
  if (v < 0.50) return mix(c1, c2, (v - 0.22) / 0.28);
  if (v < 0.78) return mix(c2, c3, (v - 0.50) / 0.28);
  return mix(c3, c4, (v - 0.78) / 0.22);
}`;

// Ten CIFAR-10 classes. Slots 1-8 follow the validated categorical order
// (dark steps); the last two are neutral tones. Identity never rests on
// colour alone: classes are also named in place and isolatable.
export const CLASS_COLORS = [
  '#338ced', '#e76624', '#00a888', '#d28e05', '#e24d8b',
  '#0aac23', '#9887ef', '#eb6263', '#c7cbe0', '#a8865c'
];

// Paint a single-channel map into an ImageData-ready canvas.
export function paintMap(ctx, data, h, w, offset, max) {
  const img = ctx.createImageData(w, h);
  for (let p = 0; p < h * w; p++) {
    const [r, g, b] = cmap(data[offset + p] / max);
    img.data[p * 4] = r; img.data[p * 4 + 1] = g; img.data[p * 4 + 2] = b; img.data[p * 4 + 3] = 255;
  }
  ctx.putImageData(img, 0, 0);
}

export function robustMax(arr) {
  // 99.7th percentile of a sample, so one hot pixel does not dim the layer.
  const n = arr.length, step = Math.max(1, Math.floor(n / 4096)), s = [];
  for (let i = 0; i < n; i += step) s.push(arr[i]);
  s.sort((a, b) => a - b);
  return Math.max(1e-6, s[Math.floor(s.length * 0.997)]);
}
