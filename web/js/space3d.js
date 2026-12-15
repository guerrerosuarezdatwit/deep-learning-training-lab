// 3D t-SNE of penultimate features, morphing through training.
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/OrbitControls.js';
import { CLASS_COLORS } from './colors.js';

const R = 6;
const VERT = `
attribute vec3 aColor; attribute float aVis; attribute float aWrong;
uniform float uScale, uOnlyWrong, uHover;
varying vec3 vC; varying float vA; varying float vW; varying float vHov;
void main(){
  vec4 mv = modelViewMatrix * vec4(position, 1.0);
  float vis = aVis * mix(1.0, aWrong, uOnlyWrong);
  vHov = step(abs(float(gl_VertexID) - uHover), 0.5);
  gl_PointSize = uScale * (0.7 + 0.5 * aWrong * uOnlyWrong + vHov * 1.5) / -mv.z * step(0.01, vis);
  gl_Position = projectionMatrix * mv;
  vC = aColor; vA = vis; vW = aWrong;
}`;
const FRAG = `
precision highp float;
varying vec3 vC; varying float vA; varying float vW; varying float vHov;
void main(){
  vec2 d = gl_PointCoord - 0.5; float r = length(d);
  if (r > 0.5) discard;
  float ring = smoothstep(0.36, 0.42, r) * (1.0 - smoothstep(0.46, 0.5, r));
  vec3 c = mix(vC, vec3(0.043,0.078,0.2), ring * 0.8);
  c = mix(c, vec3(0.97,0.89,0.39), vHov);
  gl_FragColor = vec4(c, vA * (1.0 - smoothstep(0.45, 0.5, r)));
}`;

export class SpaceView {
  constructor(canvas, labelsEl) {
    this.scene = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(45, 1, 0.1, 200);
    this.camera.position.set(9, 6, 12);
    this.controls = new OrbitControls(this.camera, canvas);
    this.controls.enableDamping = true;
    this.controls.autoRotate = true;
    this.controls.autoRotateSpeed = 0.5;
    this.labelsEl = labelsEl;
    this.t = 1; this.playing = false; this.onlyWrong = false;
    this.mask = new Array(10).fill(1);
    this.hover = -1;
    const $ = s => document.querySelector(s);
    $('#tsEpoch').oninput = e => { this.t = +e.target.value; this.playing = false; $('#playTs').classList.remove('on'); };
    $('#playTs').onclick = e => {
      this.playing = !this.playing; if (this.playing && this.t >= 0.999) this.t = 0;
      e.target.classList.toggle('on', this.playing);
    };
    $('#onlyWrong').onclick = e => {
      this.onlyWrong = !this.onlyWrong; e.target.classList.toggle('on', this.onlyWrong);
      if (this.mat) this.mat.uniforms.uOnlyWrong.value = +this.onlyWrong;
    };
    const leg = $('#leg');
    leg.addEventListener('click', e => {
      const b = e.target.closest('button'); if (!b) return;
      const k = +b.dataset.k; this.mask[k] = this.mask[k] ? 0 : 1; this.applyMask();
    });
    leg.addEventListener('dblclick', e => {
      const b = e.target.closest('button'); if (!b) return;
      const k = +b.dataset.k; const solo = this.mask.every((m, i) => (i === k) === !!m);
      this.mask = this.mask.map((_, i) => solo || i === k ? 1 : 0); this.applyMask();
    });
    this.ray = new THREE.Raycaster(); this.ray.params.Points.threshold = 0.12;
  }

  load(emb, gallery, evalj, classes, atlasCtx) {
    this.emb = emb; this.gallery = gallery; this.evalj = evalj; this.classes = classes; this.atlasCtx = atlasCtx;
    this.scene.clear(); this.labelsEl.innerHTML = '';
    const n = emb.n;
    const geo = new THREE.BufferGeometry();
    this.pos = new Float32Array(n * 3);
    geo.setAttribute('position', new THREE.BufferAttribute(this.pos, 3));
    const col = new Float32Array(n * 3), wrong = new Float32Array(n);
    this.vis = new Float32Array(n).fill(1);
    // Raw sRGB values: the custom shader writes them straight to the screen.
    const rgb = CLASS_COLORS.map(h => [1, 3, 5].map(k => parseInt(h.slice(k, k + 2), 16) / 255));
    for (let i = 0; i < n; i++) {
      col.set(rgb[gallery.labels[i]], i * 3);
      wrong[i] = evalj.gallery_pred[i] !== gallery.labels[i] ? 1 : 0;
    }
    geo.setAttribute('aColor', new THREE.BufferAttribute(col, 3));
    geo.setAttribute('aWrong', new THREE.BufferAttribute(wrong, 1));
    geo.setAttribute('aVis', new THREE.BufferAttribute(this.vis, 1));
    geo.boundingSphere = new THREE.Sphere(new THREE.Vector3(), R * 1.5);
    this.mat = new THREE.ShaderMaterial({
      vertexShader: VERT, fragmentShader: FRAG, transparent: true, depthWrite: false,
      uniforms: { uScale: { value: 320 }, uOnlyWrong: { value: +this.onlyWrong }, uHover: { value: -1 } }
    });
    this.points = new THREE.Points(geo, this.mat);
    this.scene.add(this.points);
    const grid = new THREE.GridHelper(R * 3, 18, 0x26336a, 0x16214d);
    grid.position.y = -R * 1.2; this.scene.add(grid);
    this.wrongCount = wrong.reduce((a, b) => a + b, 0);

    this.centroidLabels = classes.map((name, k) => {
      const d = document.createElement('div'); d.className = 'lbl'; d.innerHTML = '<b></b>';
      d.firstChild.textContent = name; d.firstChild.style.color = CLASS_COLORS[k];
      this.labelsEl.append(d); return d;
    });
    document.querySelector('#leg').innerHTML = classes.map((name, k) =>
      `<button data-k="${k}"><i style="background:${CLASS_COLORS[k]}"></i>${name}</button>`).join('');
    this.applyMask();
    this.t = 1; document.querySelector('#tsEpoch').value = 1;
  }

  applyMask() {
    for (let i = 0; i < this.emb.n; i++) this.vis[i] = this.mask[this.gallery.labels[i]];
    this.points.geometry.attributes.aVis.needsUpdate = true;
    document.querySelectorAll('#leg button').forEach(b => b.classList.toggle('off', !this.mask[+b.dataset.k]));
  }

  hoverAt(p) {
    if (!this.points) return null;
    this.ray.setFromCamera(p, this.camera);
    const hits = this.ray.intersectObject(this.points).filter(h => this.vis[h.index] && (!this.onlyWrong || this.points.geometry.attributes.aWrong.array[h.index]));
    const i = hits.length ? hits[0].index : -1;
    this.mat.uniforms.uHover.value = i;
    if (i < 0) return null;
    const cv = document.createElement('canvas'); cv.width = cv.height = 32;
    const r = Math.floor(i / this.gallery.cols), c = i % this.gallery.cols;
    cv.getContext('2d').putImageData(this.atlasCtx.getImageData(c * 32, r * 32, 32, 32), 0, 0);
    const y = this.gallery.labels[i], pr = this.evalj.gallery_pred[i];
    const t = document.createElement('div');
    t.innerHTML = `<b></b><br><span></span>`;
    t.firstChild.textContent = `True: ${this.classes[y]}`;
    t.lastChild.textContent = pr === y ? `Predicted correctly (${(this.evalj.gallery_conf[i] * 100).toFixed(0)}%)`
      : `Predicted ${this.classes[pr]} (${(this.evalj.gallery_conf[i] * 100).toFixed(0)}%)`;
    return [cv, t];
  }

  update(dt, w, h) {
    if (!this.emb) return;
    const F = this.emb.frames, last = F.length - 1;
    if (this.playing) {
      this.t = Math.min(1, this.t + dt / 10);
      document.querySelector('#tsEpoch').value = this.t;
      if (this.t >= 1) { this.playing = false; document.querySelector('#playTs').classList.remove('on'); }
    }
    const f = this.t * last, i0 = Math.min(last - 1, Math.floor(f)), u = f - i0;
    const s = u * u * (3 - 2 * u);
    const A = F[i0].xyz, B = F[i0 + 1].xyz;
    for (let k = 0; k < A.length; k++) this.pos[k] = (A[k] + (B[k] - A[k]) * s) * R;
    this.points.geometry.attributes.position.needsUpdate = true;
    const ep = F[i0].epoch + (F[i0 + 1].epoch - F[i0].epoch) * u;
    const sil = F[i0].silhouette + (F[i0 + 1].silhouette - F[i0].silhouette) * s;
    if (Math.abs((this._ep ?? -1) - ep) > 0.01 || this._mw !== this.onlyWrong) {
      this._ep = ep; this._mw = this.onlyWrong;
      document.querySelector('#tsKv').innerHTML = [
        ['Epoch', ep.toFixed(1)], ['Class separation (silhouette)', sil.toFixed(3)],
        ['Points', `${this.emb.n.toLocaleString()} test images`],
        ['Misclassified at the end', `${this.wrongCount}`],
        ['Placed by', `${this.emb.source || 'features'} · ${this.emb.feature_dim}-d`]
      ].map(([a, b]) => `<span>${a}</span><span>${b}</span>`).join('');
    }
    this.controls.update();
    // Class names at centroids.
    const v = new THREE.Vector3();
    const sums = Array.from({ length: 10 }, () => [0, 0, 0, 0]);
    for (let i = 0; i < this.emb.n; i++) {
      const s4 = sums[this.gallery.labels[i]];
      s4[0] += this.pos[i * 3]; s4[1] += this.pos[i * 3 + 1]; s4[2] += this.pos[i * 3 + 2]; s4[3]++;
    }
    sums.forEach((s4, k) => {
      const el = this.centroidLabels[k];
      if (!this.mask[k]) { el.style.display = 'none'; return; }
      v.set(s4[0] / s4[3], s4[1] / s4[3], s4[2] / s4[3]).project(this.camera);
      el.style.display = v.z < 1 ? '' : 'none';
      el.style.transform = `translate(${(v.x + 1) / 2 * w}px, ${(1 - v.y) / 2 * h}px) translate(-50%, -50%)`;
    });
  }

  activate(on) { this.labelsEl.style.display = on ? '' : 'none'; this.controls.enabled = on; }
}
