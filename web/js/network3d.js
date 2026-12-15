// 3D view of the network: every channel of every layer is a translucent
// slice showing its real activation map for the current image.
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/OrbitControls.js';
import { GLSL_CMAP, robustMax } from './colors.js';

const VERT = `
attribute float aCh;
varying vec2 vUv; varying float vCh;
void main(){
  vUv = uv; vCh = aCh;
  gl_Position = projectionMatrix * modelViewMatrix * instanceMatrix * vec4(position, 1.0);
}`;

const FRAG = `
precision highp float;
uniform sampler2D uTex; uniform vec2 uAtlas; uniform vec2 uTile; uniform float uCols;
uniform float uMax, uReveal, uDim, uHover, uFlash, uAlpha;
varying vec2 vUv; varying float vCh;
${GLSL_CMAP}
void main(){
  float col = mod(vCh, uCols), row = floor(vCh / uCols);
  vec2 px = vec2(col, row) * uTile + vec2(vUv.x, 1.0 - vUv.y) * uTile;
  float v = clamp(texture2D(uTex, px / uAtlas).r / uMax, 0.0, 1.0);
  vec2 e = min(vUv, 1.0 - vUv);
  float edge = 1.0 - smoothstep(0.0, 0.03, min(e.x, e.y));
  float hov = step(abs(vCh - uHover), 0.5);
  vec3 c = cmap(v) + uFlash * vec3(0.25, 0.3, 0.6);
  float a = (0.03 + 0.85 * pow(v, 1.3)) * uAlpha + edge * 0.14 + hov * 0.55;
  c = mix(c, vec3(0.97, 0.89, 0.39), hov * edge);
  gl_FragColor = vec4(c * a * uReveal * uDim, 1.0);
}`;

export class NetworkView {
  constructor(canvas, labelsEl) {
    this.scene = new THREE.Scene();
    this.scene.fog = new THREE.FogExp2(0x0b1433, 0.012);
    this.camera = new THREE.PerspectiveCamera(34, 1, 0.1, 400);
    this.controls = new OrbitControls(this.camera, canvas);
    this.controls.enableDamping = true;
    this.controls.autoRotate = true;
    this.controls.autoRotate = false;
    this.sway = true;
    this.labelsEl = labelsEl;
    this.group = new THREE.Group();
    this.scene.add(this.group);
    this.explode = 0.15;
    this.selected = 0;
    this.hover = { layer: -1, ch: -1 };
    this.time = 0;
    this.passStart = -10;
    this.onSelect = () => {};
    this.onHover = () => {};
    this.raycaster = new THREE.Raycaster();
    this.initParticles();
    this.addFloor();
  }

  addFloor() {
    const g = new THREE.GridHelper(80, 80, 0x26336a, 0x16214d);
    g.position.y = -5.2;
    g.material.transparent = true; g.material.opacity = 0.5;
    this.scene.add(g);
  }

  initParticles() {
    const n = 700;
    this.pT = new Float32Array(n);
    this.pYZ = new Float32Array(n * 2);
    for (let i = 0; i < n; i++) {
      this.pT[i] = Math.random();
      this.pYZ[i * 2] = Math.random() * 2 - 1;
      this.pYZ[i * 2 + 1] = Math.random() * 2 - 1;
    }
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(n * 3), 3));
    geo.setAttribute('color', new THREE.BufferAttribute(new Float32Array(n * 3), 3));
    this.particles = new THREE.Points(geo, new THREE.PointsMaterial({
      size: 0.07, vertexColors: true, transparent: true, opacity: 0.9,
      blending: THREE.AdditiveBlending, depthWrite: false
    }));
    this.scene.add(this.particles);
  }

  // layers: [{name,label,c,h,w}] (input handled separately, vector appended)
  build(meta, first) {
    this.group.clear();
    this.labelsEl.innerHTML = '';
    this.layers = [];
    this.placed = false;

    // Input image plane.
    this.inCanvas = document.createElement('canvas');
    this.inCanvas.width = this.inCanvas.height = 32;
    this.inTex = new THREE.CanvasTexture(this.inCanvas);
    this.inTex.magFilter = THREE.NearestFilter;
    this.inTex.colorSpace = THREE.SRGBColorSpace;
    const inMesh = new THREE.Mesh(
      new THREE.PlaneGeometry(1, 1).rotateY(-Math.PI / 2),
      new THREE.MeshBasicMaterial({ map: this.inTex, side: THREE.DoubleSide })
    );
    this.group.add(inMesh);
    this.inMesh = inMesh;
    this.inLabel = this.label('Input', '3 × 32 × 32');

    const shapes = first.taps.map((t, i) => ({ ...t, label: meta.taps[i].label }));
    const last = first.taps[first.taps.length - 1];
    const vecLen = meta.head.type === 'flatten_linear' ? last.c * last.h * last.w : last.c;
    const cols = vecLen >= 1024 ? 32 : 16;
    shapes.push({
      name: meta.head.type === 'flatten_linear' ? 'flatten' : 'global max pool',
      label: 'Feature vector', c: 1, h: vecLen / cols, w: cols, vector: true
    });

    for (const s of shapes) {
      const cols = Math.ceil(Math.sqrt(s.c));
      const rows = Math.ceil(s.c / cols);
      const data = new Float32Array(cols * s.w * rows * s.h);
      const tex = new THREE.DataTexture(data, cols * s.w, rows * s.h, THREE.RedFormat, THREE.FloatType);
      tex.magFilter = tex.minFilter = THREE.NearestFilter;
      tex.needsUpdate = true;
      const mat = new THREE.ShaderMaterial({
        vertexShader: VERT, fragmentShader: FRAG,
        uniforms: {
          uTex: { value: tex }, uAtlas: { value: new THREE.Vector2(cols * s.w, rows * s.h) },
          uTile: { value: new THREE.Vector2(s.w, s.h) }, uCols: { value: cols },
          uMax: { value: 1 }, uReveal: { value: 1 }, uDim: { value: 1 },
          uHover: { value: -1 }, uFlash: { value: 0 },
          uAlpha: { value: Math.min(1, 4.2 / Math.sqrt(s.c)) }
        },
        transparent: true, depthWrite: false, blending: THREE.AdditiveBlending, side: THREE.DoubleSide
      });
      const geo = new THREE.PlaneGeometry(1, 1).rotateY(-Math.PI / 2);
      const mesh = new THREE.InstancedMesh(geo, mat, s.c);
      const ch = new Float32Array(s.c).map((_, i) => i);
      geo.setAttribute('aCh', new THREE.InstancedBufferAttribute(ch, 1));
      mesh.frustumCulled = false;
      mesh.userData.layer = this.layers.length;
      this.group.add(mesh);
      const size = s.vector ? 4.6 * Math.min(1, s.h / 64) + 0.6 : 1.1 + 0.1 * s.h;
      const sy = s.vector ? size : size, sz = s.vector ? size * s.w / s.h : size;
      this.layers.push({
        ...s, cols, rows, data, tex, mat, mesh, sy, sz,
        len: 0, x: 0,
        thick: s.vector ? 0.05 : 0.45 + 0.0048 * s.c,
        lbl: this.label(s.vector ? 'Feature vector' : s.name,
          s.vector ? `${s.c * s.h * s.w} values` : `${s.c} × ${s.h} × ${s.w}`)
      });
    }

    // Output bars.
    this.bars = [];
    const barMat = c => new THREE.MeshBasicMaterial({ color: c, transparent: true, opacity: 0.95 });
    meta.classes.forEach((name, k) => {
      const m = new THREE.Mesh(new THREE.BoxGeometry(1, 0.3, 0.3).translate(0.5, 0, 0), barMat(0x3b4fd8));
      this.group.add(m);
      this.bars.push({ mesh: m, p: 0.1, target: 0.1, lbl: this.label(name, '', 'out') });
      this.bars[k].lbl.lastChild.remove();
    });
    this.outLabel = this.label('Softmax', '10 classes');
    this.layout(true);
    this.frame();
  }

  label(title, sub, cls = '') {
    const d = document.createElement('div');
    d.className = 'lbl ' + cls;
    d.innerHTML = '<b></b><span></span>';
    d.firstChild.textContent = title;
    d.lastChild.textContent = sub;
    this.labelsEl.appendChild(d);
    return d;
  }

  layout(instant) {
    // Target lengths, then smooth towards them.
    let x = 0;
    const inSize = 4.4;
    this.inMesh.scale.set(1, inSize, inSize);
    this.inMesh.position.set(x, 0, 0);
    this.inLabel.pos = new THREE.Vector3(x, inSize / 2 + 0.25, 0);
    x += 1.6;
    this.layers.forEach((L, i) => {
      const spread = 1 + this.explode * 4;
      let target = L.thick * spread;
      if (i === this.selected && !L.vector) target = Math.max(target, Math.min(9, L.c * 0.11));
      L.len = instant ? target : L.len + (target - L.len) * 0.12;
      L.x = x;
      const step = L.c > 1 ? L.len / (L.c - 1) : 0;
      const m = new THREE.Matrix4();
      for (let c = 0; c < L.c; c++) {
        m.makeScale(1, L.sy, L.sz).setPosition(x + c * step, 0, 0);
        L.mesh.setMatrixAt(c, m);
      }
      L.mesh.instanceMatrix.needsUpdate = true;
      L.lbl.pos = new THREE.Vector3(x + L.len / 2, L.sy / 2 + 0.25, 0);
      x += L.len + 1.9;
    });
    x += 2.2;
    this.outX = x;
    this.bars.forEach((b, k) => {
      b.p += (b.target - b.p) * (instant ? 1 : 0.12);
      const len = 0.06 + b.p * 4.5, y = 2.25 - k * 0.5;
      b.mesh.scale.x = len;
      b.mesh.position.set(x, y, 0);
      b.lbl.pos = new THREE.Vector3(x - 0.15, y, 0);
    });
    this.outLabel.pos = new THREE.Vector3(x + 1, 2.95, 0);
    x += 4.6;
    this.span = x;
    if (instant) this.group.position.x = -x / 2;
    if (instant && !this.placed) {
      this.placed = true;
      const fit = Math.max(1, 1.25 / this.camera.aspect);
      const d = new THREE.Vector3(-0.8, 0.34, 0.5).normalize().multiplyScalar(x * 1.18 * fit);
      this.controls.target.set(-x * 0.12, 0.4, 0);
      this.camera.position.copy(this.controls.target).add(d);
    }
  }

  setImage(rgba) {
    const ctx = this.inCanvas.getContext('2d');
    ctx.putImageData(new ImageData(new Uint8ClampedArray(rgba), 32, 32), 0, 0);
    this.inTex.needsUpdate = true;
  }

  setResult(res, meta, replay = true) {
    const all = [...res.taps];
    const last = res.taps[res.taps.length - 1];
    let vec;
    if (meta.head.type === 'flatten_linear') vec = last.data;
    else {
      vec = new Float32Array(last.c);
      const hw = last.h * last.w;
      for (let c = 0; c < last.c; c++) {
        let m = -Infinity;
        for (let p = 0; p < hw; p++) m = Math.max(m, last.data[c * hw + p]);
        vec[c] = m;
      }
    }
    const L = this.layers[this.layers.length - 1];
    all.push({ data: vec, c: 1, h: L.h, w: L.w });

    all.forEach((t, i) => {
      const Ly = this.layers[i];
      const W = Ly.cols * t.w;
      Ly.data.fill(0);
      for (let c = 0; c < t.c; c++) {
        const col = c % Ly.cols, row = Math.floor(c / Ly.cols);
        for (let y = 0; y < t.h; y++)
          for (let x = 0; x < t.w; x++)
            Ly.data[(row * t.h + y) * W + col * t.w + x] = t.data[c * t.h * t.w + y * t.w + x];
      }
      Ly.tex.needsUpdate = true;
      const max = robustMax(t.data);
      Ly.mat.uniforms.uMax.value = max;
      // Exposure: keep the summed glow of all stacked slices roughly constant,
      // so dense layers do not blow out to white and sparse ones stay visible.
      let fill = 0;
      for (let i = 0; i < t.data.length; i++) fill += Math.min(1, Math.max(0, t.data[i] / max)) ** 1.3;
      fill /= t.data.length;
      Ly.mat.uniforms.uAlpha.value = Math.min(1.2, Math.max(0.04, 2.2 / (t.c * Math.max(fill, 1e-3))));
      Ly.values = t;
    });
    res.probs.forEach((p, k) => { this.bars[k].target = p; });
    const top = res.probs.indexOf(Math.max(...res.probs));
    this.bars.forEach((b, k) => {
      b.mesh.material.color.set(k === top ? 0xf7e463 : 0x3b4fd8);
      b.lbl.classList.toggle('sel', k === top);
    });
    if (replay) this.passStart = this.time;
  }

  replay() { this.passStart = this.time; }

  setSelected(i) {
    this.selected = i;
    this.layers.forEach((L, k) => L.lbl.classList.toggle('sel', k === i));
  }

  pick(ndc) {
    this.raycaster.setFromCamera(ndc, this.camera);
    const hits = this.raycaster.intersectObjects(this.layers.map(L => L.mesh), false);
    if (!hits.length) return null;
    // Prefer the slice in front within the selected layer.
    const h = hits[0];
    return { layer: h.object.userData.layer, ch: h.instanceId };
  }

  setHover(h) {
    this.layers.forEach((L, i) => { L.mat.uniforms.uHover.value = h && h.layer === i ? h.ch : -1; });
  }

  update(dt, w, hgt) {
    if (!this.layers) return;
    this.time += dt;
    this.layout(false);
    if (this.sway) {
      // Gentle back-and-forth orbit instead of a full spin.
      const off = this.camera.position.clone().sub(this.controls.target);
      off.applyAxisAngle(new THREE.Vector3(0, 1, 0), Math.cos(this.time * 0.18) * 0.06 * dt);
      this.camera.position.copy(this.controls.target).add(off);
    }
    this.controls.update();

    // Forward-pass wave.
    const t = this.time - this.passStart;
    const n = this.layers.length;
    this.inMesh.material.opacity = 1;
    this.layers.forEach((L, i) => {
      const r = Math.min(1, Math.max(0, (t - 0.15 - i * 0.16) / 0.3));
      L.mat.uniforms.uReveal.value = r;
      L.mat.uniforms.uFlash.value = Math.max(0, 1 - Math.abs(t - 0.3 - i * 0.16) / 0.18) * 0.8;
      L.mat.uniforms.uDim.value = 1;
    });
    const barsOn = t > 0.2 + n * 0.16;
    this.bars.forEach(b => { b.mesh.visible = barsOn || t < 0; });

    // Particles flowing through the network.
    const pos = this.particles.geometry.attributes.position.array;
    const col = this.particles.geometry.attributes.color.array;
    const speed = t < 2 ? 0.28 : 0.06;
    const x0 = this.group.position.x, span = this.span;
    for (let i = 0; i < this.pT.length; i++) {
      this.pT[i] = (this.pT[i] + dt * speed * (0.6 + (i % 7) / 10)) % 1;
      const x = x0 + this.pT[i] * span;
      const size = this.sizeAt(this.pT[i] * span) * 0.5;
      pos[i * 3] = x; pos[i * 3 + 1] = this.pYZ[i * 2] * size; pos[i * 3 + 2] = this.pYZ[i * 2 + 1] * size;
      const f = this.pT[i];
      col[i * 3] = 0.3 + f * 0.7; col[i * 3 + 1] = 0.55 + f * 0.35; col[i * 3 + 2] = 0.9 - f * 0.6;
    }
    this.particles.geometry.attributes.position.needsUpdate = true;
    this.particles.geometry.attributes.color.needsUpdate = true;
    this.particles.material.opacity = t < 2 ? 0.9 : 0.35;

    this.placeLabels(w, hgt);
  }

  sizeAt(x) {
    let s = 4.4;
    for (const L of this.layers) if (x > L.x) s = L.vector ? L.sy * 0.6 : L.sy;
    return s;
  }

  placeLabels(w, h) {
    const v = new THREE.Vector3();
    const all = [this.inLabel, ...this.layers.map(L => L.lbl), ...this.bars.map(b => b.lbl), this.outLabel];
    for (const el of all) {
      if (!el.pos) continue;
      v.copy(el.pos).add(this.group.position).project(this.camera);
      const vis = v.z < 1 && Math.abs(v.x) < 1.1 && Math.abs(v.y) < 1.1;
      el.style.display = vis ? '' : 'none';
      if (vis) el.style.transform = `translate(${(v.x + 1) / 2 * w}px, ${(1 - v.y) / 2 * h}px) ${el.classList.contains('out') ? 'translate(-100%, -50%)' : 'translate(-50%, -100%)'}`;
    }
  }

  frame() {
    const box = new THREE.Box3().setFromObject(this.group);
    this.box = box;
  }

  activate(on) {
    this.labelsEl.style.display = on ? '' : 'none';
    this.controls.enabled = on;
  }
}
