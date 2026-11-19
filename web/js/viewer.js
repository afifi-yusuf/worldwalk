// JourneyViewer: renders a journey (a chain of panoramas joined by blended
// transitions) on an unbounded yaw axis with WebGL2.
//
// Panoramas live in one TEXTURE_2D_ARRAY (all 2048x1024) that works as an LRU
// cache; each frame binds only the segments the camera can see.

import { VERT, FRAG, MAX_SEG, MAX_TR, SEAM_N } from './shaders.js';
import { api } from './api.js';

const DEG = Math.PI / 180;
const TEX_W = 2048;
const TEX_H = 1024;
const LAYERS = 8;
const METHODS = { cut: 0, linear: 1, cosine: 2, multiband: 3, seam: 4, seam_multiband: 5 };
const ALIGN = { none: 0, similarity: 1, flow: 2 };

export const DEFAULT_OPTIONS = {
  method: 'multiband',
  align: 'similarity',
  color: true,
  linear: true,
  widthScale: 1,
  colorWindow: 2,
  seamWidth: 6,
  bands: 5,
  showSeams: false,
};

function loadImage(url) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.crossOrigin = 'anonymous';
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error(`failed to load ${url}`));
    img.src = url;
  });
}

function decodeFlow(b64, w, h) {
  const bin = atob(b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return new Float32Array(bytes.buffer, 0, w * h * 2);
}

export class JourneyViewer {
  // `camera` lets several viewers share one {yaw, pitch, fov} object (the study
  // page shows two blends in lockstep); `passive` viewers draw the shared
  // camera but leave animation to the active one.
  constructor(canvas, { keyboard = false, onFrame = null, onLoad = null, camera = null, passive = false } = {}) {
    this.canvas = canvas;
    const gl = canvas.getContext('webgl2', { antialias: false, alpha: false, powerPreference: 'high-performance' });
    if (!gl) throw new Error('This browser does not support WebGL2.');
    this.gl = gl;
    this.cam = camera || { yaw: 0, pitch: 0, fov: 90 };
    this.passive = passive;
    this._drawnSig = '';
    this.vel = 0;
    this.autoSpeed = 0;
    this.keys = new Set();
    this.anim = null;
    this.sweep = null;
    this.opts = { ...DEFAULT_OPTIONS };
    this.onFrame = onFrame;
    this.onLoad = onLoad;
    this.journey = null;
    this.trans = [];
    this.segs = [];
    this.layers = Array.from({ length: LAYERS }, () => ({ pano: null, state: 'empty', used: 0 }));
    this.loading = new Map();
    this.flowTex = new Map();
    this.dirty = true;
    this.destroyed = false;
    this.lastFrameEmit = 0;
    this._initGL();
    this._initInput(keyboard);
    this._last = performance.now();
    this._raf = requestAnimationFrame((t) => this._tick(t));
  }

  get yaw() { return this.cam.yaw; }
  set yaw(v) { this.cam.yaw = v; }
  get pitch() { return this.cam.pitch; }
  set pitch(v) { this.cam.pitch = v; }
  get fov() { return this.cam.fov; }
  set fov(v) { this.cam.fov = v; }

  // ---------------------------------------------------------------- setup
  _initGL() {
    const gl = this.gl;
    const sh = (type, src) => {
      const s = gl.createShader(type);
      gl.shaderSource(s, src);
      gl.compileShader(s);
      if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
      return s;
    };
    const prog = gl.createProgram();
    gl.attachShader(prog, sh(gl.VERTEX_SHADER, VERT));
    gl.attachShader(prog, sh(gl.FRAGMENT_SHADER, FRAG));
    gl.linkProgram(prog);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(prog));
    this.prog = prog;
    gl.useProgram(prog);

    const vao = gl.createVertexArray();
    gl.bindVertexArray(vao);
    const buf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, buf);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW);
    const loc = gl.getAttribLocation(prog, 'aPos');
    gl.enableVertexAttribArray(loc);
    gl.vertexAttribPointer(loc, 2, gl.FLOAT, false, 0, 0);

    this.u = {};
    const n = gl.getProgramParameter(prog, gl.ACTIVE_UNIFORMS);
    for (let i = 0; i < n; i++) {
      const info = gl.getActiveUniform(prog, i);
      const name = info.name.replace(/\[0\]$/, '');
      this.u[name] = gl.getUniformLocation(prog, info.name);
    }

    this.panoTex = gl.createTexture();
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D_ARRAY, this.panoTex);
    const levels = Math.floor(Math.log2(TEX_W)) + 1;
    gl.texStorage3D(gl.TEXTURE_2D_ARRAY, levels, gl.RGBA8, TEX_W, TEX_H, LAYERS);
    gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
    gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_WRAP_S, gl.REPEAT);
    gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.uniform1i(this.u.uPanos, 0);

    this.zeroFlow = this._makeFlowTexture(new Float32Array(2), 1, 1);
    for (let k = 0; k < MAX_TR; k++) gl.uniform1i(this.u[`uFlow${k}`], 1 + k);

    this.scratch = document.createElement('canvas');
    this.scratch.width = TEX_W;
    this.scratch.height = TEX_H;
  }

  _makeFlowTexture(data, w, h) {
    const gl = this.gl;
    const t = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, t);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RG16F, w, h, 0, gl.RG, gl.FLOAT, data);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    return t;
  }

  _initInput(keyboard) {
    const c = this.canvas;
    c.style.touchAction = 'none';
    let drag = null;
    c.addEventListener('pointerdown', (e) => {
      c.setPointerCapture(e.pointerId);
      drag = { x: e.clientX, y: e.clientY, t: performance.now(), v: 0 };
      this.vel = 0;
      this.anim = null;
      this.userBusy = true;
      this.cam.busy = true;
      c.classList.add('dragging');
    });
    c.addEventListener('pointermove', (e) => {
      if (!drag) return;
      const scale = this.fov / c.clientWidth;
      const dx = e.clientX - drag.x;
      const dy = e.clientY - drag.y;
      const now = performance.now();
      const dt = Math.max(1, now - drag.t) / 1000;
      this.yaw -= dx * scale;
      this.pitch = Math.max(-85, Math.min(85, this.pitch + dy * scale));
      drag.v = 0.7 * drag.v + 0.3 * (-dx * scale / dt);
      drag.x = e.clientX;
      drag.y = e.clientY;
      drag.t = now;
      this.dirty = true;
    });
    const end = () => {
      if (!drag) return;
      if (performance.now() - drag.t < 80) this.vel = Math.max(-400, Math.min(400, drag.v));
      drag = null;
      this.userBusy = false;
      this.cam.busy = false;
      c.classList.remove('dragging');
    };
    c.addEventListener('pointerup', end);
    c.addEventListener('pointercancel', end);
    c.addEventListener('wheel', (e) => {
      e.preventDefault();
      this.fov = Math.max(30, Math.min(120, this.fov * Math.exp(e.deltaY * 0.001)));
      this.dirty = true;
    }, { passive: false });
    if (keyboard) {
      this._keydown = (e) => this._key(e, true);
      this._keyup = (e) => this._key(e, false);
      window.addEventListener('keydown', this._keydown);
      window.addEventListener('keyup', this._keyup);
    }
    this._resizeObs = new ResizeObserver(() => { this.dirty = true; });
    this._resizeObs.observe(c);
  }

  _key(e, down) {
    if (this.canvas.offsetParent === null) return; // hidden page
    const tag = (e.target && e.target.tagName) || '';
    if (['INPUT', 'TEXTAREA', 'SELECT'].includes(tag)) return;
    const k = e.key;
    if (['ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown', 'a', 'd', 'w', 's'].includes(k)) {
      e.preventDefault();
      if (down) this.keys.add(k); else this.keys.delete(k);
      this.anim = null;
      return;
    }
    if (!down) return;
    if (k === ' ') {
      e.preventDefault();
      this.autoSpeed = this.autoSpeed ? 0 : (this.lastAutoSpeed || 20);
      if (this.autoSpeed) this.lastAutoSpeed = this.autoSpeed;
      this.emit(true);
    } else if (k === 'n' || k === 'N') this.jumpTransition(+1);
    else if (k === 'p' || k === 'P') this.jumpTransition(-1);
    else if (k === '+' || k === '=') { this.fov = Math.max(30, this.fov - 8); this.dirty = true; }
    else if (k === '-' || k === '_') { this.fov = Math.min(120, this.fov + 8); this.dirty = true; }
    else if (k === 'r' || k === 'R') { this.pitch = 0; this.fov = 90; this.dirty = true; }
  }

  // ---------------------------------------------------------------- API
  setOptions(o) {
    Object.assign(this.opts, o);
    this.dirty = true;
  }

  setJourney(journey, { yaw = 0, pitch = 0 } = {}) {
    this.journey = journey;
    this.segs = journey.segments;
    this.trans = journey.transitions || [];
    this.yaw = yaw;
    this.pitch = pitch;
    this.vel = 0;
    this.anim = null;
    this.sweep = null;
    const keep = new Set(this.trans.map((t) => t.key));
    for (const [k, tex] of this.flowTex) {
      if (!keep.has(k)) { this.gl.deleteTexture(tex); this.flowTex.delete(k); }
    }
    for (const t of this.trans) this._ensureFlow(t);
    this.dirty = true;
    this._ensureResident();
  }

  setPano(pano, yaw = 0, meta = {}) {
    this.setJourney({ segments: [{ pano, offset: 0, level: meta.level || null, ...meta }], transitions: [], total_degrees: 360 }, { yaw: yaw });
  }

  setAutoRotate(degPerSec) {
    this.autoSpeed = degPerSec;
    if (degPerSec) this.lastAutoSpeed = degPerSec;
    this.dirty = true;
  }

  animateTo(yaw, ms = 900) {
    this.anim = { from: this.yaw, to: yaw, t0: performance.now(), ms };
    this.vel = 0;
  }

  setSweep(from, to, degPerSec = 20) {
    this.sweep = from == null ? null : { from, to, speed: degPerSec, dir: 1 };
    if (this.sweep) this.yaw = from;
    this.dirty = true;
  }

  jumpTransition(dir) {
    if (!this.trans.length) return;
    const centers = this.trans.map((t) => t.center);
    let target;
    if (dir > 0) target = centers.find((c) => c > this.yaw + 1);
    else target = [...centers].reverse().find((c) => c < this.yaw - 1);
    if (target == null) target = dir > 0 ? this.journey.total_degrees : 0;
    this.animateTo(target, 1200);
  }

  state() {
    const T = this.trans;
    let seg = 0;
    while (seg < T.length && this.yaw > T[seg].center) seg++;
    let near = -1;
    let best = Infinity;
    T.forEach((t, j) => {
      const d = Math.abs(this.yaw - t.center);
      if (d < best) { best = d; near = j; }
    });
    const inWindow = near >= 0 && best < (T[near].width * this.opts.widthScale) / 2 + 10;
    return {
      yaw: this.yaw,
      pitch: this.pitch,
      fov: this.fov,
      segment: seg,
      nearest: near,
      inWindow,
      total: this.journey ? this.journey.total_degrees : 360,
      autoSpeed: this.autoSpeed,
    };
  }

  emit(force = false) {
    const now = performance.now();
    if (!this.onFrame || (!force && now - this.lastFrameEmit < 80)) return;
    this.lastFrameEmit = now;
    this.onFrame(this.state());
  }

  destroy() {
    this.destroyed = true;
    cancelAnimationFrame(this._raf);
    if (this._keydown) {
      window.removeEventListener('keydown', this._keydown);
      window.removeEventListener('keyup', this._keyup);
    }
    this._resizeObs.disconnect();
    const lose = this.gl.getExtension('WEBGL_lose_context');
    if (lose) lose.loseContext();
  }

  // ---------------------------------------------------------------- textures
  _layerOf(pano) {
    return this.layers.findIndex((l) => l.pano === pano && l.state !== 'empty');
  }

  _neededRange() {
    const h = this._visibleHalfRange();
    const lo = this.yaw - h;
    const hi = this.yaw + h;
    const T = this.trans;
    if (!T.length) return { j0: 0, j1: -1, segs: [0] };
    const act = [];
    for (let j = 0; j < T.length; j++) {
      const pl = j > 0 ? (T[j - 1].center + T[j].center) / 2 : -Infinity;
      const pu = j < T.length - 1 ? (T[j].center + T[j + 1].center) / 2 : Infinity;
      const wc = (T[j].width * this.opts.widthScale * Math.max(1, this.opts.colorWindow)) / 2;
      if ((pu >= lo && pl <= hi) || (T[j].center + wc >= lo && T[j].center - wc <= hi)) act.push(j);
    }
    if (!act.length) {
      // Shouldn't happen (partitions cover the axis) — fall back to nearest.
      let near = 0;
      T.forEach((t, j) => { if (Math.abs(t.center - this.yaw) < Math.abs(T[near].center - this.yaw)) near = j; });
      act.push(near);
    }
    while (act.length > MAX_TR) {
      // Drop the transition farthest from the view centre.
      if (Math.abs(T[act[0]].center - this.yaw) > Math.abs(T[act[act.length - 1]].center - this.yaw)) act.shift();
      else act.pop();
    }
    const j0 = act[0];
    const j1 = act[act.length - 1];
    const segs = [];
    for (let s = j0; s <= j1 + 1; s++) segs.push(s);
    return { j0, j1, segs };
  }

  _ensureResident() {
    if (!this.segs.length) return;
    const { segs } = this._neededRange();
    const want = [...segs];
    const last = segs[segs.length - 1];
    for (let s = last + 1; s <= Math.min(this.segs.length - 1, last + 2); s++) want.push(s);
    if (segs[0] - 1 >= 0) want.push(segs[0] - 1);
    const needed = new Set(segs.map((s) => this.segs[s].pano));
    const now = performance.now();
    for (const s of want) {
      const pano = this.segs[s].pano;
      const li = this.layers.findIndex((l) => l.pano === pano);
      if (li >= 0) { this.layers[li].used = now; continue; }
      this._load(pano, needed);
    }
  }

  _alloc(pano, protect) {
    let best = -1;
    let bestUsed = Infinity;
    this.layers.forEach((l, i) => {
      if (l.pano && protect.has(l.pano)) return;
      const u = l.pano ? l.used : -1;
      if (u < bestUsed) { bestUsed = u; best = i; }
    });
    if (best < 0) best = 0;
    this.layers[best] = { pano, state: 'loading', used: performance.now() };
    return best;
  }

  _load(pano, protect) {
    if (this.loading.has(pano)) return this.loading.get(pano);
    const layer = this._alloc(pano, protect);
    const p = (async () => {
      try {
        const thumb = await loadImage(api.thumbUrl(pano));
        if (this.destroyed || this.layers[layer].pano !== pano) return;
        const ctx = this.scratch.getContext('2d');
        ctx.drawImage(thumb, 0, 0, TEX_W, TEX_H);
        this._upload(layer, this.scratch);
        this.layers[layer].state = 'thumb';
        this.dirty = true;
        const full = await loadImage(api.imageUrl(pano));
        if (this.destroyed || this.layers[layer].pano !== pano) return;
        this._upload(layer, full);
        this.layers[layer].state = 'full';
        this.dirty = true;
        if (this.onLoad) this.onLoad(pano);
      } catch (e) {
        console.warn(e);
        if (this.layers[layer].pano === pano) this.layers[layer] = { pano: null, state: 'empty', used: 0 };
      } finally {
        this.loading.delete(pano);
      }
    })();
    this.loading.set(pano, p);
    return p;
  }

  _upload(layer, source) {
    const gl = this.gl;
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D_ARRAY, this.panoTex);
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
    gl.texSubImage3D(gl.TEXTURE_2D_ARRAY, 0, 0, 0, layer, TEX_W, TEX_H, 1, gl.RGBA, gl.UNSIGNED_BYTE, source);
    gl.generateMipmap(gl.TEXTURE_2D_ARRAY);
  }

  _ensureFlow(t) {
    if (!t.flow || this.flowTex.has(t.key)) return;
    const f = t.flow;
    this.flowTex.set(t.key, this._makeFlowTexture(decodeFlow(f.data, f.w, f.h), f.w, f.h));
  }

  // ---------------------------------------------------------------- frame
  _visibleHalfRange() {
    const c = this.canvas;
    const tx = Math.tan((this.fov * DEG) / 2);
    const ty = (tx * c.clientHeight) / Math.max(1, c.clientWidth);
    const vhalf = Math.atan(ty) / DEG;
    if (Math.abs(this.pitch) + vhalf >= 88) return 180;
    const cp = Math.cos(this.pitch * DEG);
    const sp = Math.sin(this.pitch * DEG);
    let m = 0;
    for (const sy of [-1, 0, 1]) {
      const r = [tx, sy * ty, 1];
      const z = -r[1] * sp + r[2] * cp;
      m = Math.max(m, Math.abs(Math.atan2(r[0], z) / DEG));
    }
    return Math.min(180, m + 3);
  }

  _tick(t) {
    if (this.destroyed) return;
    const dt = Math.min(0.1, (t - this._last) / 1000);
    this._last = t;
    let moved = false;
    if (this.passive) {
      // driven by a shared camera
    } else if (this.anim) {
      const a = this.anim;
      const k = Math.min(1, (t - a.t0) / a.ms);
      const e = k < 0.5 ? 4 * k * k * k : 1 - Math.pow(-2 * k + 2, 3) / 2;
      this.yaw = a.from + (a.to - a.from) * e;
      if (k >= 1) this.anim = null;
      moved = true;
    } else if (this.sweep && !this.cam.busy) {
      const s = this.sweep;
      this.yaw += s.dir * s.speed * dt;
      if (this.yaw > s.to) { this.yaw = s.to; s.dir = -1; }
      if (this.yaw < s.from) { this.yaw = s.from; s.dir = 1; }
      moved = true;
    } else {
      if (this.autoSpeed && !this.cam.busy) { this.yaw += this.autoSpeed * dt; moved = true; }
      if (Math.abs(this.vel) > 0.5) {
        this.yaw += this.vel * dt;
        this.vel *= Math.exp(-dt / 0.35);
        moved = true;
      } else this.vel = 0;
    }
    const kspeed = 70;
    if (this.keys.has('ArrowLeft') || this.keys.has('a')) { this.yaw -= kspeed * dt; moved = true; }
    if (this.keys.has('ArrowRight') || this.keys.has('d')) { this.yaw += kspeed * dt; moved = true; }
    if (this.keys.has('ArrowUp') || this.keys.has('w')) { this.pitch = Math.min(85, this.pitch + 45 * dt); moved = true; }
    if (this.keys.has('ArrowDown') || this.keys.has('s')) { this.pitch = Math.max(-85, this.pitch - 45 * dt); moved = true; }
    if (moved) this.dirty = true;
    const sig = `${this.yaw.toFixed(4)}|${this.pitch.toFixed(4)}|${this.fov.toFixed(3)}`;
    if (sig !== this._drawnSig) this.dirty = true;
    if (this.dirty) {
      this._drawnSig = sig;
      this.dirty = false;
      this._draw();
      this.emit();
    }
    this._raf = requestAnimationFrame((tt) => this._tick(tt));
  }

  _draw() {
    const gl = this.gl;
    const c = this.canvas;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.max(1, Math.round(c.clientWidth * dpr));
    const h = Math.max(1, Math.round(c.clientHeight * dpr));
    if (c.width !== w || c.height !== h) { c.width = w; c.height = h; }
    gl.viewport(0, 0, w, h);
    if (!this.segs.length) {
      gl.clearColor(0.05, 0.06, 0.07, 1);
      gl.clear(gl.COLOR_BUFFER_BIT);
      return;
    }
    this._ensureResident();
    const { j0, j1, segs } = this._neededRange();
    const u = this.u;
    gl.useProgram(this.prog);

    const tx = Math.tan((this.fov * DEG) / 2);
    const ty = (tx * h) / w;
    gl.uniform1f(u.uYaw, this.yaw);
    gl.uniform1f(u.uPitch, this.pitch);
    gl.uniform2f(u.uTan, tx, ty);
    const pixelAngle = (2 * tx) / w;
    const texelAngle = (2 * Math.PI) / TEX_W;
    gl.uniform1f(u.uLod, Math.max(0, Math.log2(pixelAngle / texelAngle)));

    const off = new Float32Array(MAX_SEG);
    const lay = new Float32Array(MAX_SEG).fill(-1);
    const lev = new Float32Array(9 * MAX_SEG);
    segs.forEach((s, i) => {
      const seg = this.segs[s];
      off[i] = seg.offset || 0;
      const li = this._layerOf(seg.pano);
      lay[i] = li;
      const R = seg.level || [1, 0, 0, 0, 1, 0, 0, 0, 1];
      lev.set(R, 9 * i);
    });
    for (let i = segs.length; i < MAX_SEG; i++) lev.set([1, 0, 0, 0, 1, 0, 0, 0, 1], 9 * i);
    gl.uniform1i(u.uNumSeg, segs.length);
    gl.uniform1fv(u.uSegOffset, off);
    gl.uniform1fv(u.uSegLayer, lay);
    gl.uniformMatrix3fv(u.uSegLevel, false, lev);

    const nT = this.trans.length ? j1 - j0 + 1 : 0;
    const center = new Float32Array(MAX_TR);
    const width = new Float32Array(MAX_TR).fill(60);
    const yawA = new Float32Array(MAX_TR);
    const yawB = new Float32Array(MAX_TR);
    const align = new Float32Array(2 * MAX_TR);
    const muA = new Float32Array(3 * MAX_TR);
    const sdA = new Float32Array(3 * MAX_TR).fill(0.2);
    const muB = new Float32Array(3 * MAX_TR);
    const sdB = new Float32Array(3 * MAX_TR).fill(0.2);
    const seam = new Float32Array(SEAM_N * MAX_TR);
    const seamPitch = new Float32Array(2 * MAX_TR);
    const flow = new Float32Array(4 * MAX_TR);
    for (let i = 0; i < MAX_TR; i++) {
      align[2 * i] = 1;
      seamPitch[2 * i] = -60;
      seamPitch[2 * i + 1] = 60;
      gl.activeTexture(gl.TEXTURE1 + i);
      gl.bindTexture(gl.TEXTURE_2D, this.zeroFlow);
    }
    for (let i = 0; i < nT; i++) {
      const t = this.trans[j0 + i];
      center[i] = t.center;
      width[i] = t.width;
      yawA[i] = t.yaw_a;
      yawB[i] = t.yaw_b;
      align[2 * i] = t.align.scale;
      align[2 * i + 1] = t.align.dpitch;
      muA.set(t.color.mu_a, 3 * i);
      sdA.set(t.color.sd_a, 3 * i);
      muB.set(t.color.mu_b, 3 * i);
      sdB.set(t.color.sd_b, 3 * i);
      seam.set(t.seam.slice(0, SEAM_N), SEAM_N * i);
      seamPitch[2 * i] = t.seam_pitch[0];
      seamPitch[2 * i + 1] = t.seam_pitch[1];
      if (t.flow && this.flowTex.has(t.key)) {
        flow.set([t.flow.x_half, t.flow.pitch_lo, t.flow.pitch_hi, 1], 4 * i);
        gl.activeTexture(gl.TEXTURE1 + i);
        gl.bindTexture(gl.TEXTURE_2D, this.flowTex.get(t.key));
      }
    }
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D_ARRAY, this.panoTex);
    gl.uniform1i(u.uNumTr, nT);
    gl.uniform1fv(u.uTrCenter, center);
    gl.uniform1fv(u.uTrWidth, width);
    gl.uniform1fv(u.uTrYawA, yawA);
    gl.uniform1fv(u.uTrYawB, yawB);
    gl.uniform2fv(u.uTrAlign, align);
    gl.uniform3fv(u.uTrMuA, muA);
    gl.uniform3fv(u.uTrSdA, sdA);
    gl.uniform3fv(u.uTrMuB, muB);
    gl.uniform3fv(u.uTrSdB, sdB);
    gl.uniform1fv(u.uTrSeam, seam);
    gl.uniform2fv(u.uTrSeamPitch, seamPitch);
    gl.uniform4fv(u.uTrFlow, flow);

    const o = this.opts;
    gl.uniform1i(u.uMethod, METHODS[o.method] ?? 3);
    gl.uniform1i(u.uAlign, ALIGN[o.align] ?? 1);
    gl.uniform1i(u.uColor, o.color ? 1 : 0);
    gl.uniform1i(u.uLinear, o.linear ? 1 : 0);
    gl.uniform1f(u.uWidthScale, o.widthScale);
    gl.uniform1f(u.uColorWindow, o.colorWindow);
    gl.uniform1f(u.uSeamWidth, o.seamWidth);
    gl.uniform1i(u.uBands, o.bands);
    gl.uniform1i(u.uShowSeams, o.showSeams ? 1 : 0);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    // Keep drawing while textures stream in.
    if (segs.some((s) => this.layers[this._layerOf(this.segs[s].pano)]?.state !== 'full')) this.dirty = true;
  }
}
