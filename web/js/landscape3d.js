// Loss surface on the PCA plane of the training trajectory.
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/OrbitControls.js';
import { GLSL_CMAP } from './colors.js';

const SIZE = 10, HEIGHT = 4.2, UP = 4; // world size, height, upsampling

const VERT = `
attribute float aH;
varying float vH; varying vec3 vN; varying vec3 vP;
void main(){
  vH = aH; vN = normalize(normalMatrix * normal);
  vec4 wp = modelMatrix * vec4(position, 1.0); vP = wp.xyz;
  gl_Position = projectionMatrix * viewMatrix * wp;
}`;
const FRAG = `
precision highp float;
uniform float uIso, uTime;
varying float vH; varying vec3 vN; varying vec3 vP;
${GLSL_CMAP}
void main(){
  vec3 n = normalize(vN);
  float l = 0.45 + 0.55 * max(dot(n, normalize(vec3(-0.4, 1.0, 0.6))), 0.0);
  vec3 c = cmap(0.08 + 0.92 * vH) * l;
  float k = vH * 18.0, f = fract(k), w = fwidth(k) * 1.1;
  float line = 1.0 - smoothstep(0.0, w, min(f, 1.0 - f));
  c = mix(c, vec3(0.93, 0.95, 1.0), line * 0.4 * uIso);
  gl_FragColor = vec4(c, 1.0);
}`;

function cubic(p0, p1, p2, p3, t) {
  return p1 + 0.5 * t * (p2 - p0 + t * (2 * p0 - 5 * p1 + 4 * p2 - p3 + t * (3 * (p1 - p2) + p3 - p0)));
}

export class LandscapeView {
  constructor(canvas, labelsEl) {
    this.scene = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(42, 1, 0.1, 200);
    this.camera.position.set(-9, 9, 11);
    this.controls = new OrbitControls(this.camera, canvas);
    this.controls.enableDamping = true;
    this.controls.autoRotate = true;
    this.controls.autoRotateSpeed = 0.3;
    this.controls.target.set(0, 0.8, 0);
    this.labelsEl = labelsEl;
    this.group = new THREE.Group();
    this.scene.add(this.group);
    this.log = true; this.iso = true;
    this.epoch = 0; this.playing = false;
    const g = new THREE.GridHelper(SIZE * 1.6, 16, 0x26336a, 0x16214d);
    g.position.y = -0.8; this.scene.add(g);
    this.bindPanel();
  }

  bindPanel() {
    const $ = s => document.querySelector(s);
    $('#epoch').oninput = e => { this.epoch = +e.target.value; this.playing = false; $('#playTraj').classList.remove('on'); this.panelEpoch(); };
    $('#playTraj').onclick = e => {
      this.playing = !this.playing;
      if (this.playing && this.epoch >= this.maxEpoch - 0.01) this.epoch = 0;
      e.target.classList.toggle('on', this.playing);
    };
    $('#logz').onclick = e => { this.log = !this.log; e.target.classList.toggle('on', this.log); this.rebuild(); };
    $('#iso').onclick = e => { this.iso = !this.iso; e.target.classList.toggle('on', this.iso); this.mat.uniforms.uIso.value = +this.iso; };
  }

  load(land, evalj) {
    this.land = land; this.evalj = evalj;
    this.maxEpoch = land.trajectory[land.trajectory.length - 1].epoch;
    this.epoch = this.maxEpoch;
    const slider = document.querySelector('#epoch');
    slider.max = this.maxEpoch; slider.value = this.maxEpoch;
    this.rebuild();
    const ev = land.explained_variance.map(v => (v * 100).toFixed(1) + '%');
    const min = Math.min(...land.loss.flat());
    document.querySelector('#landKv').innerHTML = [
      ['Model', evalj.name], ['Direction 1 explains', ev[0]], ['Direction 2 explains', ev[1]],
      ['Lowest loss on plane', min.toFixed(3)], ['Grid', `${land.alphas.length} × ${land.betas.length} points`],
      ['Evaluated on', `${land.images.toLocaleString()} validation images`]
    ].map(([a, b]) => `<span>${a}</span><span>${b}</span>`).join('');
    document.querySelector('#landNote').textContent =
      `The path is drawn on the surface. The two directions capture ${((land.explained_variance[0] + land.explained_variance[1]) * 100).toFixed(0)}% of how the weights moved; the rest happens off this plane, which is why the true loss at each epoch (right) can differ from the surface under the ball.` +
      (land.batch_norm_mode !== 'n/a' ? ' BatchNorm layers use batch statistics at every grid point.' : '');
    this.panelEpoch();
  }

  heightFn() {
    const L = this.land.loss.flat();
    const tr = this.log ? v => Math.log(v) : v => v;
    const lo = tr(Math.min(...L)), hi = tr(Math.max(...L));
    return v => (tr(v) - lo) / (hi - lo);
  }

  rebuild() {
    const { alphas, betas, loss } = this.land;
    this.group.clear();
    this.labelsEl.innerHTML = '';
    const H = this.heightFn();
    const nx = alphas.length, ny = betas.length;
    const sx = (nx - 1) * UP + 1, sy = (ny - 1) * UP + 1;
    const val = (i, j) => H(loss[Math.min(ny - 1, Math.max(0, i))][Math.min(nx - 1, Math.max(0, j))]);
    const geo = new THREE.PlaneGeometry(SIZE, SIZE, sx - 1, sy - 1).rotateX(-Math.PI / 2);
    const pos = geo.attributes.position, hs = new Float32Array(pos.count);
    for (let r = 0; r < sy; r++) for (let c = 0; c < sx; c++) {
      // Plane rows run -z -> +z; map row r to beta index (flip so +beta is far).
      const fi = (sy - 1 - r) / UP, fj = c / UP;
      const i = Math.floor(fi), j = Math.floor(fj), ti = fi - i, tj = fj - j;
      const rowv = k => cubic(val(k, j - 1), val(k, j), val(k, j + 1), val(k, j + 2), tj);
      const h = Math.min(1, cubic(rowv(i - 1), rowv(i), rowv(i + 1), rowv(i + 2), ti));
      const idx = r * sx + c;
      hs[idx] = h; pos.setY(idx, h * HEIGHT);
    }
    geo.setAttribute('aH', new THREE.BufferAttribute(hs, 1));
    geo.computeVertexNormals();
    this.mat = new THREE.ShaderMaterial({
      vertexShader: VERT, fragmentShader: FRAG, side: THREE.DoubleSide,
      uniforms: { uIso: { value: +this.iso }, uTime: { value: 0 } }
    });
    this.group.add(new THREE.Mesh(geo, this.mat));

    // Trajectory.
    const a0 = alphas[0], a1 = alphas[nx - 1], b0 = betas[0], b1 = betas[ny - 1];
    this.toWorld = (a, b) => {
      const x = (a - a0) / (a1 - a0) * SIZE - SIZE / 2;
      const z = -((b - b0) / (b1 - b0) * SIZE - SIZE / 2);
      const fj = (a - a0) / (a1 - a0) * (nx - 1), fi = (b - b0) / (b1 - b0) * (ny - 1);
      const i = Math.floor(fi), j = Math.floor(fj), ti = fi - i, tj = fj - j;
      const rowv = k => cubic(val(k, j - 1), val(k, j), val(k, j + 1), val(k, j + 2), tj);
      const h = Math.min(1, cubic(rowv(i - 1), rowv(i), rowv(i + 1), rowv(i + 2), ti));
      return new THREE.Vector3(x, h * HEIGHT + 0.12, z);
    };
    const pts = this.land.trajectory.map(p => this.toWorld(p.a, p.b));
    this.curve = new THREE.CatmullRomCurve3(pts, false, 'centripetal');
    // Lift the curve above the surface between samples.
    const segs = pts.length * 24;
    const lifted = [];
    for (let k = 0; k <= segs; k++) {
      const p = this.curve.getPoint(k / segs);
      const a = a0 + (p.x + SIZE / 2) / SIZE * (a1 - a0), b = b0 + (-p.z + SIZE / 2) / SIZE * (b1 - b0);
      lifted.push(this.toWorld(a, b));
    }
    this.path = new THREE.CatmullRomCurve3(lifted);
    const ghost = new THREE.Mesh(new THREE.TubeGeometry(this.path, segs, 0.035, 6),
      new THREE.MeshBasicMaterial({ color: 0xeef1ff, transparent: true, opacity: 0.25 }));
    this.tube = new THREE.Mesh(new THREE.TubeGeometry(this.path, segs, 0.06, 8),
      new THREE.MeshBasicMaterial({ color: 0xf7e463 }));
    this.group.add(ghost, this.tube);
    this.dots = pts.map((p, k) => {
      const d = new THREE.Mesh(new THREE.SphereGeometry(k === this.land.best_epoch ? 0.13 : 0.06, 12, 8),
        new THREE.MeshBasicMaterial({ color: k === this.land.best_epoch ? 0xe8452c : 0xeef1ff }));
      d.position.copy(p); this.group.add(d); return d;
    });
    this.ball = new THREE.Mesh(new THREE.SphereGeometry(0.2, 24, 16), new THREE.MeshBasicMaterial({ color: 0xf7e463 }));
    const glow = new THREE.Mesh(new THREE.SphereGeometry(0.42, 24, 16),
      new THREE.MeshBasicMaterial({ color: 0xf7e463, transparent: true, opacity: 0.18, blending: THREE.AdditiveBlending, depthWrite: false }));
    this.ball.add(glow);
    this.group.add(this.ball);

    // Labels.
    const ev = this.land.explained_variance;
    const lab = (t, s, p) => {
      const d = document.createElement('div'); d.className = 'lbl'; d.innerHTML = '<b></b><span></span>';
      d.firstChild.textContent = t; d.lastChild.textContent = s; d.pos = p; this.labelsEl.append(d); return d;
    };
    this.labels = [
      lab('Direction 1', `${(ev[0] * 100).toFixed(0)}% of weight motion`, new THREE.Vector3(0, 0, SIZE / 2 + 1.0)),
      lab('Direction 2', `${(ev[1] * 100).toFixed(0)}%`, new THREE.Vector3(SIZE / 2 + 1.2, 0, 0)),
      lab('Start', 'random weights', pts[0].clone().add(new THREE.Vector3(0, 0.5, 0))),
      lab('Selected checkpoint', `epoch ${this.land.best_epoch}`, pts[this.land.best_epoch].clone().add(new THREE.Vector3(0, 0.55, 0)))
    ];
    this.labels[3].classList.add('sel');
  }

  panelEpoch() {
    const e = this.epoch, k = Math.round(e);
    const tr = this.land.trajectory[k];
    const h = this.evalj.history.find(r => r.epoch === k);
    const rows = [['Epoch', `${k} of ${this.maxEpoch}`], ['Loss here (true)', tr.loss.toFixed(3)], ['Accuracy here', tr.acc.toFixed(1) + '%']];
    if (h) {
      rows.push(['Train loss', h.train_loss.toFixed(3)], ['Validation accuracy', h.val_accuracy.toFixed(2) + '%']);
      if (h.lr != null) rows.push(['Learning rate', Math.max(0, h.lr).toPrecision(2)]);
    } else rows.push(['State', 'random initialisation']);
    document.querySelector('#epochKv').innerHTML = rows.map(([a, b]) => `<span>${a}</span><span>${b}</span>`).join('');
  }

  update(dt, w, h) {
    if (!this.land) return;
    if (this.playing) {
      this.epoch = Math.min(this.maxEpoch, this.epoch + dt * this.maxEpoch / 9);
      document.querySelector('#epoch').value = this.epoch;
      this.panelEpoch();
      if (this.epoch >= this.maxEpoch) { this.playing = false; document.querySelector('#playTraj').classList.remove('on'); }
    }
    // Position along the path by epoch (uniform in epoch index).
    const n = this.land.trajectory.length - 1;
    const u = this.epoch / this.maxEpoch;
    const p = this.path.getPoint(u);
    this.ball.position.copy(p).add(new THREE.Vector3(0, 0.12, 0));
    const idx = this.tube.geometry.index.count;
    this.tube.geometry.setDrawRange(0, Math.floor(idx * u / 6) * 6);
    this.dots.forEach((d, k) => { d.visible = k <= this.epoch + 1e-6 || k === this.land.best_epoch; });
    this.controls.update();
    const v = new THREE.Vector3();
    for (const el of this.labels) {
      v.copy(el.pos).project(this.camera);
      const vis = v.z < 1;
      el.style.display = vis ? '' : 'none';
      el.style.transform = `translate(${(v.x + 1) / 2 * w}px, ${(1 - v.y) / 2 * h}px) translate(-50%, -100%)`;
    }
    void n;
  }

  activate(on) { this.labelsEl.style.display = on ? '' : 'none'; this.controls.enabled = on; }
}
