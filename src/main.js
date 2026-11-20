import '@fontsource/barlow/400.css';
import '@fontsource/barlow/500.css';
import '@fontsource/barlow-condensed/500.css';
import '@fontsource/barlow-condensed/600.css';
import './style.css';
import * as THREE from 'three';
import { distanceKm, located } from './geo.js';
import { initMap } from './map.js';

// The viewer treats rotation as a line, not a circle: `travel` is the
// unwrapped heading in radians and keeps growing as you turn. That line is
// cut into segments of `segment` degrees and each segment shows one panorama
// (a "stop") from the sequence. Seams between segments sit at fixed headings,
// so the part of the view that has crossed a seam already shows the next stop
// while the rest still shows the current one.

const DEG = Math.PI / 180;
const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)');
const canvas = document.getElementById('view');
const renderer = new THREE.WebGLRenderer({ canvas, antialias: false });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));

const placeholder = new THREE.DataTexture(new Uint8Array([10, 10, 11, 255]), 1, 1);
placeholder.colorSpace = THREE.SRGBColorSpace;
placeholder.needsUpdate = true;

const material = new THREE.ShaderMaterial({
  depthTest: false,
  uniforms: {
    uPanoA: { value: placeholder }, // before the seam
    uPanoB: { value: placeholder }, // after the seam
    uOffsetA: { value: 0 }, // extra yaw per panorama, for aligned transitions later
    uOffsetB: { value: 0 },
    uYaw: { value: 0 },
    uPitch: { value: 0 },
    uTanHalfFov: { value: 1 },
    uAspect: { value: 1 },
    uSeam: { value: 0 }, // seam heading relative to the view centre
    uBlend: { value: 0 },
    uMultiband: { value: 1 },
    uShowSeam: { value: 0 },
  },
  vertexShader: /* glsl */ `
    varying vec2 vUv;
    void main() {
      vUv = uv;
      gl_Position = vec4(position.xy, 0.0, 1.0);
    }
  `,
  fragmentShader: /* glsl */ `
    uniform sampler2D uPanoA;
    uniform sampler2D uPanoB;
    uniform float uOffsetA, uOffsetB, uYaw, uPitch, uTanHalfFov, uAspect;
    uniform float uSeam, uBlend, uMultiband, uShowSeam;
    varying vec2 vUv;

    const float PI = 3.141592653589793;
    const int BANDS = 5;

    vec2 panoUv(float lon, float lat) {
      return vec2(fract(lon / (2.0 * PI) + 0.5), lat / PI + 0.5);
    }

    // 0 before the seam, 1 after it, smooth over a band "width" radians wide.
    float crossing(float past, float width) {
      float w = clamp(past / max(width, 1e-5) + 0.5, 0.0, 1.0);
      return w * w * (3.0 - 2.0 * w);
    }

    void main() {
      vec2 p = vUv * 2.0 - 1.0;
      vec3 ray = normalize(vec3(p.x * uAspect * uTanHalfFov, p.y * uTanHalfFov, -1.0));
      float c = cos(uPitch), s = sin(uPitch);
      vec3 dir = vec3(ray.x, ray.y * c - ray.z * s, ray.y * s + ray.z * c);

      float az = atan(dir.x, -dir.z); // heading of this pixel relative to the view centre
      float lat = asin(clamp(dir.y, -1.0, 1.0));
      float lon = uYaw + az;
      float past = az - uSeam; // > 0 once this pixel is beyond the seam

      vec2 uvA = panoUv(lon + uOffsetA, lat);
      vec2 uvB = panoUv(lon + uOffsetB, lat);
      vec3 a = textureLod(uPanoA, uvA, 0.0).rgb;
      vec3 b = textureLod(uPanoB, uvB, 0.0).rgb;
      vec3 color;

      if (abs(past) > uBlend * 0.5) {
        color = past < 0.0 ? a : b;
      } else if (uMultiband < 0.5) {
        color = mix(a, b, crossing(past, uBlend));
      } else {
        // Multi-band blend. The mip chain stands in for a Gaussian pyramid:
        // the difference between neighbouring levels is one frequency band.
        // Fine detail switches over a narrow strip, so it never ghosts;
        // broad colour and brightness merge over the full blend width.
        color = vec3(0.0);
        for (int i = 0; i < BANDS; i++) {
          vec3 aNext = textureLod(uPanoA, uvA, float(i + 1)).rgb;
          vec3 bNext = textureLod(uPanoB, uvB, float(i + 1)).rgb;
          float width = uBlend * exp2(0.7 * float(i - BANDS)); // finest band ~ 1/11 of the blend
          color += mix(a - aNext, b - bNext, crossing(past, width));
          a = aNext;
          b = bNext;
        }
        color += mix(a, b, crossing(past, uBlend));
      }

      if (uShowSeam > 0.5) {
        float line = 1.0 - smoothstep(0.0, 0.004, abs(past));
        float edge = 1.0 - smoothstep(0.0, 0.002, abs(abs(past) - uBlend * 0.5));
        color = mix(color, vec3(1.0, 0.25, 0.2), max(line, edge * 0.6));
      }
      gl_FragColor = vec4(color, 1.0);
      #include <colorspace_fragment>
    }
  `,
});

const scene = new THREE.Scene();
const quad = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), material);
quad.frustumCulled = false;
scene.add(quad);
const camera = new THREE.Camera();

// ---- state -----------------------------------------------------------------

const state = {
  travel: 0, // unwrapped heading, radians
  pitch: 0,
  fov: 70 * DEG, // vertical
  segment: 180 * DEG,
  blend: 30 * DEG,
  seam: 90 * DEG, // heading of the seam inside each panorama
};
let panos = [];
let order = []; // sequence of indices into panos
let map = null;
let turn = null; // eased turn in progress: { from, to, start, duration }

const TAU = 2 * Math.PI;
const mod = (n, m) => ((n % m) + m) % m;
const pad = (n) => String(n).padStart(2, '0');

// ---- routes ----------------------------------------------------------------

// A route says, for every stop s (any integer, the line never ends in either
// direction): which panorama it shows, how far that panorama is rotated, and
// where on the travel line the seam to stop s + 1 sits.

// Manifest order, every panorama facing the same way, seams evenly spaced.
function uniformRoute() {
  return {
    matched: false,
    length: () => order.length,
    pano: (s) => panos[order[mod(s, order.length)]],
    offset: () => 0,
    seamAfter: (s) => state.seam + s * state.segment,
    positionOf: (pano) => order.indexOf(panos.indexOf(pano)),
  };
}

// The loop found by scripts/build-route.mjs. Each seam joins heading `exit` of
// one panorama to heading `entry` of the next, so every stop gets its own
// rotation, and seams fall wherever those headings come round.
const MIN_DWELL = 180 * DEG; // keeps two seams from being on screen at once
function matchedRoute(stops) {
  const n = stops.length;
  const byId = new Map(panos.map((pano) => [pano.id, pano]));
  const exit = (s) => stops[mod(s, n)].exit * DEG;
  const entry = (s) => stops[mod(s, n)].entry * DEG; // seam s as seen from stop s + 1
  // Pano heading = travel + offset. Known: seams for lo..hi, offsets for lo..hi + 1.
  const first = 60 * DEG + mod(exit(0) - 60 * DEG, TAU);
  const seams = new Map([[0, first]]);
  const offsets = new Map([[0, 0], [1, mod(entry(0) - first, TAU)]]);
  let lo = 0;
  let hi = 0;
  function seamAfter(s) {
    while (hi < s) {
      const next = hi + 1;
      const from = seams.get(hi) + MIN_DWELL;
      const seam = from + mod(exit(next) - offsets.get(next) - from, TAU);
      seams.set(next, seam);
      offsets.set(next + 1, mod(entry(next) - seam, TAU));
      hi = next;
    }
    while (lo > s) {
      const prev = lo - 1;
      const until = seams.get(lo) - MIN_DWELL;
      const seam = until - mod(until - (entry(prev) - offsets.get(lo)), TAU);
      seams.set(prev, seam);
      offsets.set(prev, mod(exit(prev) - seam, TAU));
      lo = prev;
    }
    return seams.get(s);
  }
  return {
    matched: true,
    length: () => n,
    pano: (s) => byId.get(stops[mod(s, n)].id),
    offset: (s) => (seamAfter(s), seamAfter(s - 1), offsets.get(s)),
    seamAfter,
    positionOf: (pano) => stops.findIndex((stop) => stop.id === pano.id),
  };
}

let route = uniformRoute();
let routes = { manifest: route, matched: null };
let cursor = 0; // stop under the view centre, kept between frames
let origin = 0; // travel position the journey started from

function stopAt(travel) {
  while (travel >= route.seamAfter(cursor)) cursor++;
  while (travel < route.seamAfter(cursor - 1)) cursor--;
  return cursor;
}
const stopCentre = (s) => (route.seamAfter(s - 1) + route.seamAfter(s)) / 2;
const positionOfStop = (s) => mod(s, route.length());

// ---- textures --------------------------------------------------------------

const loader = new THREE.TextureLoader();
const cache = new Map(); // id -> { texture, ready }
const MAX_TEXTURES = 8;

function textureFor(pano) {
  let entry = cache.get(pano.id);
  if (!entry) {
    entry = { texture: null, ready: false };
    cache.set(pano.id, entry);
    loader.load(`/panos/${pano.id}.jpg`, (texture) => {
      texture.colorSpace = THREE.SRGBColorSpace;
      texture.wrapS = THREE.RepeatWrapping;
      // Mipmaps are the frequency bands of the multi-band blend. The shader
      // always asks for an explicit level, so the wrap seam stays clean.
      texture.generateMipmaps = true;
      texture.minFilter = THREE.LinearMipmapLinearFilter;
      entry.texture = texture;
      entry.ready = true;
    });
  }
  return entry.ready ? entry.texture : placeholder;
}

function evict(keep) {
  if (cache.size <= MAX_TEXTURES) return;
  for (const [id, entry] of cache) {
    if (cache.size <= MAX_TEXTURES) break;
    if (keep.has(id) || !entry.ready) continue;
    entry.texture.dispose();
    cache.delete(id);
  }
}

// ---- elements --------------------------------------------------------------

const $ = (id) => document.getElementById(id);
const ui = {
  stop: $('stop'),
  meta: $('meta'),
  intro: $('intro'),
  status: $('status'),
  credit: $('credit'),
  ribbon: $('ribbon'),
  ticks: document.querySelector('#ribbon .ticks'),
  stops: document.querySelector('#ribbon .stops'),
  tuneToggle: $('tuneToggle'),
  tuning: $('tuning'),
  showSeams: $('showSeams'),
  autoRotate: $('autoRotate'),
  shuffle: $('shuffle'),
  cut: $('cut'),
};

// ---- moving between stops --------------------------------------------------

const wait = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
let cutting = false;

// Near stops are reached by turning there; far ones would mean spinning
// through many places, so those dip to black and cut instead.
async function travelToSegment(k) {
  const from = stopAt(state.travel);
  const steps = Math.abs(k - from);
  if (steps === 0 || cutting) return;
  dismissIntro();
  ui.autoRotate.checked = false;

  if (steps <= 3 && !reducedMotion.matches) {
    turn = { from: state.travel, to: stopCentre(k), start: performance.now(), duration: 700 + 550 * steps };
    return;
  }
  cutting = true;
  turn = null;
  ui.cut.classList.add('on');
  await wait(reducedMotion.matches ? 0 : 270);
  state.travel = stopCentre(k);
  const target = route.pano(k);
  textureFor(target);
  for (let i = 0; i < 80 && !cache.get(target.id)?.ready; i++) await wait(50);
  ui.cut.classList.remove('on');
  cutting = false;
}

function travelToPosition(position) {
  if (position < 0) return;
  const k = stopAt(state.travel);
  const n = route.length();
  let step = mod(position - positionOfStop(k), n);
  if (step > n / 2) step -= n;
  travelToSegment(k + step);
}

// ---- input -----------------------------------------------------------------

const keys = new Set();
let drag = null;
let introGone = false;

function dismissIntro() {
  if (introGone) return;
  introGone = true;
  ui.intro.classList.add('gone');
}

canvas.addEventListener('pointerdown', (e) => {
  drag = { x: e.clientX, y: e.clientY };
  turn = null;
  canvas.setPointerCapture(e.pointerId);
  canvas.classList.add('dragging');
});
canvas.addEventListener('pointermove', (e) => {
  if (!drag) return;
  const perPixel = state.fov / canvas.clientHeight;
  state.travel -= (e.clientX - drag.x) * perPixel;
  state.pitch = THREE.MathUtils.clamp(state.pitch + (e.clientY - drag.y) * perPixel, -85 * DEG, 85 * DEG);
  drag = { x: e.clientX, y: e.clientY };
});
const endDrag = () => {
  drag = null;
  canvas.classList.remove('dragging');
};
canvas.addEventListener('pointerup', endDrag);
canvas.addEventListener('pointercancel', endDrag);
canvas.addEventListener(
  'wheel',
  (e) => {
    e.preventDefault();
    state.fov = THREE.MathUtils.clamp(state.fov * Math.exp(e.deltaY * 0.001), 30 * DEG, 100 * DEG);
  },
  { passive: false }
);

function setTuning(open) {
  ui.tuning.hidden = !open;
  ui.tuneToggle.setAttribute('aria-expanded', String(open));
}
ui.tuneToggle.addEventListener('click', () => setTuning(ui.tuning.hidden));

window.addEventListener('keydown', (e) => {
  const typing = e.target instanceof HTMLInputElement && e.target.type !== 'checkbox' && e.target.type !== 'radio';
  if (e.key === 'ArrowLeft' || e.key === 'ArrowRight') {
    if (typing) return; // let sliders use their own arrow keys
    keys.add(e.key);
    turn = null;
    e.preventDefault();
  } else if (e.key === 'n' || e.key === 'N' || e.key === 'p' || e.key === 'P') {
    // Review aid: turn straight to the next or previous seam.
    const k = stopAt(state.travel);
    const forward = e.key.toLowerCase() === 'n';
    const nearSeam = (s) => Math.abs(route.seamAfter(s) - state.travel) < 1 * DEG;
    const to = forward ? route.seamAfter(nearSeam(k) ? k + 1 : k) : route.seamAfter(nearSeam(k - 1) ? k - 2 : k - 1);
    dismissIntro();
    ui.autoRotate.checked = false;
    turn = reducedMotion.matches ? ((state.travel = to), null) : { from: state.travel, to, start: performance.now(), duration: 1400 };
  } else if (e.key === 't' || e.key === 'T') {
    setTuning(ui.tuning.hidden);
  } else if (e.key === 'Escape') {
    setTuning(false);
  } else if (e.key === ' ' && !(e.target instanceof HTMLButtonElement) && !(e.target instanceof HTMLInputElement)) {
    ui.autoRotate.checked = !ui.autoRotate.checked;
    e.preventDefault();
  }
});
window.addEventListener('keyup', (e) => keys.delete(e.key));
window.addEventListener('blur', () => keys.clear());

function bindSlider(name) {
  const input = $(name);
  const output = $(`${name}Out`);
  input.addEventListener('input', () => {
    // Keep looking at the same stop while the layout changes underneath.
    const k = stopAt(state.travel);
    const span = () => [route.seamAfter(k - 1), route.seamAfter(k)];
    const [a, b] = span();
    const within = (state.travel - a) / (b - a);
    state[name] = Number(input.value) * DEG;
    const [a2, b2] = span();
    state.travel = a2 + within * (b2 - a2);
    output.textContent = `${input.value}°`;
    turn = null;
  });
  output.textContent = `${input.value}°`;
}
['segment', 'blend', 'seam'].forEach(bindSlider);

document.querySelectorAll('input[name="blendMode"]').forEach((radio) =>
  radio.addEventListener('change', () => {
    if (radio.checked) material.uniforms.uMultiband.value = radio.value === 'multiband' ? 1 : 0;
  })
);

// Which route is in use. The even-spacing controls only apply to the
// manifest-order route, so they are disabled on the matched one.
function setRoute(name) {
  if (!routes[name]) name = 'manifest';
  route = routes[name];
  cursor = 0;
  odometerStop = null;
  travelledKm = 0;
  // Start a quarter turn before the first seam, inside stop 0.
  state.travel = origin = route.seamAfter(0) - 90 * DEG;
  turn = null;
  ribbonStops.forEach((stop) => (stop.segment = null));
  document.querySelectorAll('input[name="routeMode"]').forEach((radio) => {
    radio.checked = radio.value === name;
    if (radio.value === 'matched') radio.disabled = !routes.matched;
  });
  for (const id of ['segment', 'seam', 'shuffle']) $(id).disabled = route.matched;
}
document.querySelectorAll('input[name="routeMode"]').forEach((radio) =>
  radio.addEventListener('change', () => radio.checked && setRoute(radio.value))
);

ui.shuffle.addEventListener('click', () => {
  if (route.matched) return;
  const slot = positionOfStop(stopAt(state.travel));
  const current = order[slot];
  for (let i = order.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1));
    [order[i], order[j]] = [order[j], order[i]];
  }
  // Keep the stop on screen where it is in the sequence.
  const at = order.indexOf(current);
  [order[slot], order[at]] = [order[at], order[slot]];
  ribbonStops.forEach((stop) => (stop.segment = null));
});

// ---- route ribbon ----------------------------------------------------------

// A fixed pool of thumbnails that is re-used as the route slides past. Each
// one sits where its segment is on the travel line, so turning right pulls
// the next stop in from the right until it reaches the needle.
const RIBBON_REACH = 5;
const ribbonStops = [];

function buildRibbon() {
  for (let i = -RIBBON_REACH; i <= RIBBON_REACH; i++) {
    const button = document.createElement('button');
    button.type = 'button';
    button.className = 'stop';
    const img = document.createElement('img');
    img.alt = '';
    img.draggable = false;
    const label = document.createElement('span');
    button.append(img, label);
    const stop = { button, img, label, segment: null };
    button.addEventListener('click', () => travelToSegment(stop.segment));
    ui.stops.append(button);
    ribbonStops.push(stop);
  }
}

function updateRibbon(current) {
  // 180 degrees of turning is one standard thumbnail wide; a stop you stay in
  // for longer gets a proportionally longer thumbnail.
  const standard = ribbonStops[0].button.offsetHeight / 0.31;
  const gap = 8;
  const pxPerRad = (standard + gap) / Math.PI;
  ribbonStops.forEach((stop, i) => {
    // Slots keep their stop as long as possible so images are not reloaded.
    const k = current + mod(i - current, ribbonStops.length) - RIBBON_REACH;
    if (stop.segment !== k) {
      stop.segment = k;
      const position = positionOfStop(k);
      stop.img.src = `/panos/thumbs/${route.pano(k).id}.jpg`;
      stop.label.textContent = pad(position + 1);
      stop.button.setAttribute('aria-label', `Go to stop ${position + 1}`);
    }
    const from = route.seamAfter(k - 1);
    const width = Math.round((route.seamAfter(k) - from) * pxPerRad - gap);
    if (stop.width !== width) stop.button.style.width = `${(stop.width = width)}px`;
    const x = (from - state.travel) * pxPerRad + gap / 2;
    stop.button.style.transform = `translate3d(${x.toFixed(1)}px, 0, 0)`;
    stop.button.classList.toggle('current', k === current);
  });
  // Ruler: one tick every 30 degrees, sliding with the view.
  const tick = 30 * DEG * pxPerRad;
  ui.ticks.style.setProperty('--tick', `${tick}px`);
  ui.ticks.style.backgroundPositionX = `calc(50% - ${mod(state.travel * pxPerRad, tick).toFixed(1)}px)`;
}

// ---- frame -----------------------------------------------------------------

function resize() {
  const { clientWidth: w, clientHeight: h } = canvas;
  const ratio = renderer.getPixelRatio();
  if (canvas.width !== Math.round(w * ratio) || canvas.height !== Math.round(h * ratio)) {
    renderer.setSize(w, h, false);
  }
  material.uniforms.uAspect.value = w / h;
}

const easeInOut = (t) => (t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2);
let last = performance.now();
let shownTitle = null;
let shownMeta = '';
let odometerStop = null;
let travelledKm = 0;

function frame(now) {
  const dt = Math.min((now - last) / 1000, 0.1);
  last = now;

  if (turn) {
    const t = Math.min((now - turn.start) / turn.duration, 1);
    state.travel = turn.from + (turn.to - turn.from) * easeInOut(t);
    if (t === 1) turn = null;
  } else {
    let rate = 0;
    if (keys.has('ArrowRight')) rate += 60;
    if (keys.has('ArrowLeft')) rate -= 60;
    if (ui.autoRotate.checked && !drag) rate += 12;
    state.travel += rate * DEG * dt;
  }
  if (!introGone && Math.abs(state.travel - origin) > 25 * DEG) dismissIntro();

  resize();

  // The seam nearest the view centre: stop k is before it, k + 1 after.
  const current = stopAt(state.travel);
  const toNext = route.seamAfter(current) - state.travel;
  const fromPrevious = state.travel - route.seamAfter(current - 1);
  const k = toNext <= fromPrevious ? current : current - 1;
  const seamHeading = route.seamAfter(k);
  const before = route.pano(k);
  const after = route.pano(k + 1);

  const u = material.uniforms;
  u.uPanoA.value = textureFor(before);
  u.uPanoB.value = textureFor(after);
  u.uOffsetA.value = route.offset(k);
  u.uOffsetB.value = route.offset(k + 1);
  u.uYaw.value = mod(state.travel, TAU);
  u.uPitch.value = state.pitch;
  u.uTanHalfFov.value = Math.tan(state.fov / 2);
  u.uSeam.value = seamHeading - state.travel;
  u.uBlend.value = state.blend;
  u.uShowSeam.value = ui.showSeams.checked ? 1 : 0;

  // Warm the neighbours so the next seam is ready before it is visible.
  const keep = new Set([before.id, after.id]);
  for (const n of [k - 1, k + 2]) {
    const pano = route.pano(n);
    keep.add(pano.id);
    textureFor(pano);
  }
  evict(keep);

  renderer.render(scene, camera);

  const position = positionOfStop(current);
  const pano = route.pano(current);

  // The title is the place when it is known, otherwise the stop number.
  const title = pano.place ?? `Stop ${pad(position + 1)}`;
  if (title !== shownTitle) {
    ui.stop.textContent = title;
    if (shownTitle !== null) {
      ui.stop.classList.remove('arrive');
      void ui.stop.offsetWidth; // restart the arrival animation
      ui.stop.classList.add('arrive');
    }
    shownTitle = title;
  }
  const credit = pano.credit ? `Image: ${pano.credit}` : '';
  if (ui.credit.textContent !== credit) ui.credit.textContent = credit;
  // Odometer: distance between the places of every stop passed through.
  if (odometerStop === null) odometerStop = current;
  for (; odometerStop !== current; odometerStop += Math.sign(current - odometerStop)) {
    const here = route.pano(odometerStop);
    const there = route.pano(odometerStop + Math.sign(current - odometerStop));
    if (located(here) && located(there)) travelledKm += distanceKm(here, there);
  }
  const turns = Math.abs(state.travel - origin) / TAU;
  const meta =
    `Stop ${position + 1} of ${route.length()} · ${turns.toFixed(1)} ${turns.toFixed(1) === '1.0' ? 'turn' : 'turns'}` +
    (travelledKm >= 1 ? ` · ${Math.round(travelledKm).toLocaleString()} km travelled` : '') +
    (pano.placeholder ? ' · placeholder location' : '');
  if (meta !== shownMeta) ui.meta.textContent = shownMeta = meta;

  const loading = !cache.get(pano.id)?.ready;
  if (loading !== (ui.status.textContent !== '')) ui.status.textContent = loading ? 'Loading panorama…' : '';

  updateRibbon(current);
  // The map's flight is tied to the seam: it leaves as the seam comes into
  // view on the right and lands as the seam leaves on the left.
  const FLIGHT = 45 * DEG;
  const crossed = THREE.MathUtils.clamp((FLIGHT - (seamHeading - state.travel)) / (2 * FLIGHT), 0, 1);
  const compass = (stopPano, s) => (stopPano.heading ?? 0) + (state.travel + route.offset(s)) / DEG;
  map?.update({
    from: before,
    to: after,
    t: crossed * crossed * (3 - 2 * crossed),
    bearingFrom: compass(before, k),
    bearingTo: compass(after, k + 1),
  });

  requestAnimationFrame(frame);
}

async function start() {
  const response = await fetch('/panos.json').catch(() => null);
  if (!response?.ok) {
    ui.status.textContent = 'No panoramas found. Run "npm run prepare-data", then reload.';
    return;
  }
  try {
    panos = await response.json();
  } catch {
    ui.status.textContent = 'No panoramas found. Run "npm run prepare-data", then reload.';
    return;
  }
  order = panos.map((_, i) => i);
  const found = await fetch('/route.json')
    .then((r) => r.json())
    .catch(() => null);
  if (found?.stops?.length) routes.matched = matchedRoute(found.stops);
  setRoute(routes.matched ? 'matched' : 'manifest');
  buildRibbon();
  requestAnimationFrame(frame);
  // The globe loads in the background so it never holds up the viewer.
  initMap(panos)
    .then((ready) => (map = ready))
    .catch((error) => console.error('Map failed to load', error));
}

start();
