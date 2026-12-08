import '@fontsource/barlow/400.css';
import '@fontsource/barlow/500.css';
import '@fontsource/barlow-condensed/500.css';
import '@fontsource/barlow-condensed/600.css';
import './style.css';
import * as THREE from 'three';
import { distanceKm } from './geo.js';
import { MIN_DWELL, createPlanner, localTime, zoneOffset } from './journey.js';
import { SEAM_REACH, SEAM_ROWS, fitSeam } from './seam.js';
import { initMap } from './map.js';
import { initPlanner } from './planner.js';
import { initXr } from './xr.js';
import { initMotion } from './motion.js';
import { initXray } from './xray.js';

// The viewer treats rotation as a line, not a circle: `travel` is the
// unwrapped heading in radians and keeps growing as you turn. A journey cuts
// that line into stops, one panorama each. The seam between two stops sits at
// a fixed point on the line, so the part of the view that has crossed it
// already shows the next place while the rest still shows the current one.

const DEG = Math.PI / 180;
const TAU = 2 * Math.PI;
const FAR = 1e6; // stands in for "no seam in this direction"
const PANO_BASE = (import.meta.env.VITE_PANO_BASE || '/panos').replace(/\/$/, '');
const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)');
const coarse = window.matchMedia('(pointer: coarse)');
const canvas = document.getElementById('view');
const renderer = new THREE.WebGLRenderer({ canvas, antialias: false });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));

const placeholder = new THREE.DataTexture(new Uint8Array([10, 10, 11, 255]), 1, 1);
placeholder.colorSpace = THREE.SRGBColorSpace;
placeholder.needsUpdate = true;
// Depth for a panorama that has none yet: everything infinitely far, which
// draws it exactly as without depth.
const flat = new THREE.DataTexture(new Uint8Array([0]), 1, 1, THREE.RedFormat);
flat.needsUpdate = true;
const MAX_DISPARITY = 1 / 0.75; // as in scripts/depth.mjs: 255 in a depth map means 0.75 m away
const straight = new THREE.DataTexture(new Uint8Array([128]), 1, 1, THREE.RedFormat);
straight.needsUpdate = true;

// Looks: a grade applied to the finished picture. Besides style, one grade
// over every panorama makes pictures from different cameras sit together.
const LOOKS = [
  { name: 'Film', contrast: 1.1, saturation: 1.08, warm: [1.02, 1, 0.97], shadow: [0.95, 1, 1.07], highlight: [1.05, 1, 0.94], vignette: 0.36, grain: 0.03, fade: 0.03 },
  { name: 'Natural', contrast: 1, saturation: 1, warm: [1, 1, 1], shadow: [1, 1, 1], highlight: [1, 1, 1], vignette: 0.14, grain: 0, fade: 0 },
  { name: 'Golden hour', contrast: 1.08, saturation: 1.16, warm: [1.12, 1, 0.82], shadow: [1.04, 0.97, 1.02], highlight: [1.1, 1, 0.86], vignette: 0.42, grain: 0.02, fade: 0.04 },
  { name: 'Postcard', contrast: 1.16, saturation: 1.38, warm: [1.03, 1.01, 0.98], shadow: [0.97, 1, 1.05], highlight: [1.03, 1.01, 0.97], vignette: 0.22, grain: 0, fade: 0 },
  { name: 'Noir', contrast: 1.32, saturation: 0, warm: [1, 1, 1], shadow: [0.97, 1, 1.04], highlight: [1.02, 1, 0.97], vignette: 0.56, grain: 0.07, fade: 0.02 },
  { name: 'Neon', contrast: 1.2, saturation: 1.42, warm: [0.97, 0.98, 1.08], shadow: [0.8, 0.9, 1.3], highlight: [1.22, 0.95, 1.12], vignette: 0.48, grain: 0.03, fade: 0 },
];

const material = new THREE.ShaderMaterial({
  depthTest: false,
  uniforms: {
    uPanoA: { value: placeholder }, // before the seam
    uPanoB: { value: placeholder }, // after the seam
    uOffsetA: { value: 0 }, // each panorama's own rotation
    uOffsetB: { value: 0 },
    uYaw: { value: 0 },
    uPitch: { value: 0 },
    uHeadYaw: { value: 0 }, // in a headset: where the head faces in the room (xr.js)
    uDepthA: { value: flat }, // in a headset: each panorama's inverse depth (scripts/depth.mjs)
    uDepthB: { value: flat },
    uMaxDisparity: { value: MAX_DISPARITY },
    uParallax: { value: 1 },
    uCentre: { value: new THREE.Vector3() }, // where in the room the panoramas were taken from
    uTanHalfFov: { value: 1 },
    uAspect: { value: 1 },
    uSeam: { value: 0 }, // seam heading relative to the view centre
    uBlend: { value: 0 },
    uMultiband: { value: 1 },
    uShowSeam: { value: 0 },
    uCurve: { value: straight }, // how far the seam bends at each height
    uCurveSpan: { value: SEAM_REACH * DEG },
    uGainA: { value: new THREE.Vector3(1, 1, 1) },
    uGainB: { value: new THREE.Vector3(1, 1, 1) },
    uMatchReach: { value: 75 * DEG },
    uSweep: { value: 0 },
    uTime: { value: 0 },
    uContrast: { value: 1 },
    uSaturation: { value: 1 },
    uWarm: { value: new THREE.Vector3(1, 1, 1) },
    uShadow: { value: new THREE.Vector3(1, 1, 1) },
    uHighlight: { value: new THREE.Vector3(1, 1, 1) },
    uVignette: { value: 0 },
    uGrain: { value: 0 },
    uFade: { value: 0 },
    uDim: { value: 1 },
  },
  vertexShader: /* glsl */ `
    varying vec2 vUv;
    #ifdef XR
    varying vec3 vWorldDir;
    #endif
    void main() {
      vUv = uv;
      #ifdef XR
        // In a headset each eye has its own, off-centre view: the ray through
        // this corner comes from the eye's projection, turned into the room.
        // Points on the near plane interpolate linearly across the screen.
        vec4 near = inverse(projectionMatrix) * vec4(position.xy, -1.0, 1.0);
        vWorldDir = transpose(mat3(viewMatrix)) * (near.xyz / near.w);
      #endif
      gl_Position = vec4(position.xy, 0.0, 1.0);
    }
  `,
  fragmentShader: /* glsl */ `
    uniform sampler2D uPanoA;
    uniform sampler2D uPanoB;
    uniform sampler2D uCurve;
    uniform float uOffsetA, uOffsetB, uYaw, uPitch, uTanHalfFov, uAspect;
    uniform float uSeam, uBlend, uMultiband, uShowSeam, uCurveSpan, uMatchReach, uSweep, uTime;
    uniform float uContrast, uSaturation, uVignette, uGrain, uFade, uDim;
    uniform vec3 uGainA, uGainB, uWarm, uShadow, uHighlight;
    varying vec2 vUv;
    #ifdef XR
    varying vec3 vWorldDir;
    uniform float uHeadYaw, uMaxDisparity, uParallax;
    uniform sampler2D uDepthA, uDepthB;
    uniform vec3 uCentre;
    #endif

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

    // The seam is not a straight line: at each height it sits where the two
    // pictures agree best (worked out in seam.js when both have loaded).
    float seamBend(float lat) {
      return (texture2D(uCurve, vec2(0.5, lat / PI + 0.5)).r * 2.0 - 1.0) * uCurveSpan;
    }

    #ifdef XR
    // Headings are measured from where the head faces, so "relative to the
    // view centre" means the same here as on a screen.
    float headingOf(vec3 d) {
      return mod(atan(d.x, -d.z) - uHeadYaw + PI, 2.0 * PI) - PI;
    }

    // Where the ray from an eye at offset e (from the centre, where the
    // panoramas were taken) along r meets the street, as a direction from the
    // centre. Both panoramas share that one surface: each its own depth away
    // from the seam, and across the seam a ramp from one to the other as wide
    // as the colour blend. So the seam is painted on the street, in the same
    // place for both eyes, and depth never jumps where the picture does not.
    // The point on the ray as far away as the surface in its current direction
    // gives a better direction; three rounds settle it, since an eye is never
    // far off-centre next to the distances in a street. With e = 0 it is r.
    vec3 throughDepth(vec3 e, vec3 r) {
      vec3 d = r;
      float er = dot(e, r), ee = dot(e, e);
      for (int i = 0; i < 3; i++) {
        float az = headingOf(d), lat = asin(clamp(d.y, -1.0, 1.0)), lon = uYaw + az;
        float w = crossing(az - uSeam - seamBend(lat), uBlend);
        float disparity = 0.0; // blended as 1 / distance, as the eyes judge depth
        if (w < 1.0) disparity += (1.0 - w) * textureLod(uDepthA, panoUv(lon + uOffsetA, lat), 0.0).r;
        if (w > 0.0) disparity += w * textureLod(uDepthB, panoUv(lon + uOffsetB, lat), 0.0).r;
        float far = 1.0 / max(disparity * uMaxDisparity, 1e-3);
        float t = -er + sqrt(max(er * er - ee + far * far, 0.0));
        d = normalize(e + t * r);
      }
      return d;
    }
    #endif

    void main() {
      vec2 p = vUv * 2.0 - 1.0;
      #ifdef XR
        // Find where this eye's ray meets the street. From there on the picture
        // is worked out as on a screen, from that point's direction from the
        // centre: the panorama, seam and all, laid on the street.
        vec3 dir = normalize(vWorldDir);
        if (uParallax > 0.5) dir = throughDepth(cameraPosition - uCentre, dir); // xr.js keeps the head within reach of the centre
        float az = headingOf(dir);
      #else
        vec3 ray = normalize(vec3(p.x * uAspect * uTanHalfFov, p.y * uTanHalfFov, -1.0));
        float c = cos(uPitch), s = sin(uPitch);
        vec3 dir = vec3(ray.x, ray.y * c - ray.z * s, ray.y * s + ray.z * c);
        float az = atan(dir.x, -dir.z); // heading of this pixel relative to the view centre
      #endif
      float lat = asin(clamp(dir.y, -1.0, 1.0));
      float lon = uYaw + az;
      float past = az - uSeam - seamBend(lat); // > 0 once this pixel is beyond the seam

      // Near the seam each picture leans towards the other's colour.
      vec3 ga = mix(vec3(1.0), uGainA, 1.0 - smoothstep(0.0, uMatchReach, -past));
      vec3 gb = mix(vec3(1.0), uGainB, 1.0 - smoothstep(0.0, uMatchReach, past));

      vec2 uvA = panoUv(lon + uOffsetA, lat);
      vec2 uvB = panoUv(lon + uOffsetB, lat);
      vec3 a = textureLod(uPanoA, uvA, 0.0).rgb * ga;
      vec3 b = textureLod(uPanoB, uvB, 0.0).rgb * gb;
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
          vec3 aNext = textureLod(uPanoA, uvA, float(i + 1)).rgb * ga;
          vec3 bNext = textureLod(uPanoB, uvB, float(i + 1)).rgb * gb;
          float width = uBlend * exp2(0.7 * float(i - BANDS)); // finest band ~ 1/11 of the blend
          color += mix(a - aNext, b - bNext, crossing(past, width));
          a = aNext;
          b = bNext;
        }
        color += mix(a, b, crossing(past, uBlend));
      }

      // A soft wash of light that rides the seam across the view.
      // It brightens what is there, so it stays gentle on dark streets.
      color += uSweep * vec3(1.0, 0.8, 0.5) * exp(-pow(past / 0.42, 2.0)) * (0.15 + 2.0 * color);

      if (uShowSeam > 0.5) {
        float line = 1.0 - smoothstep(0.0, 0.004, abs(past));
        float edge = 1.0 - smoothstep(0.0, 0.002, abs(abs(past) - uBlend * 0.5));
        color = mix(color, vec3(1.0, 0.25, 0.2), max(line, edge * 0.6));
      }

      // The look, applied in display space.
      vec3 g = pow(max(color, 0.0), vec3(1.0 / 2.2)) * uWarm;
      float l = dot(g, vec3(0.299, 0.587, 0.114));
      g = mix(vec3(l), g, uSaturation);
      g = (g - 0.5) * uContrast + 0.5;
      g *= mix(uShadow, uHighlight, smoothstep(0.05, 0.85, l));
      g = g * (1.0 - uFade) + uFade * 0.55;
      // Vignette and grain belong to a screen. In a headset a vignette is
      // tunnel vision and grain differs between the eyes, so both are left out.
      #ifndef XR
        float r = length(p * vec2(uAspect, 1.0)) / length(vec2(uAspect, 1.0));
        g *= 1.0 - uVignette * smoothstep(0.3, 1.05, r);
        g += (fract(sin(dot(gl_FragCoord.xy + mod(uTime, 10.0) * 61.0, vec2(12.9898, 78.233))) * 43758.5453) - 0.5) * uGrain;
      #endif
      color = pow(clamp(g, 0.0, 1.0), vec3(2.2)) * uDim;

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
const xr = initXr({
  renderer,
  material,
  geometry: quad.geometry,
  button: document.getElementById('enterVr'),
  onSelect: () => {
    const depth = document.getElementById('depth');
    depth.checked = !depth.checked;
  },
});

// ---- state -----------------------------------------------------------------

const state = {
  travel: 0, // unwrapped heading, radians
  pitch: 0,
  fov: 70 * DEG, // vertical
  blend: 30 * DEG,
  look: 0,
};
let graph = null;
let planner = null;
let search = null; // which way of scoring seams the trips use: a key of graph.modes
let map = null;
let journey = null; // { stops, km, from, to, cities }
let mode = 'plan'; // 'plan' while choosing a trip, 'travel' once under way
let turn = null; // eased turn in progress: { from, to, start, duration }

const mod = (n, m) => ((n % m) + m) % m;
const clamp = THREE.MathUtils.clamp;

// ---- routes ----------------------------------------------------------------

// A route says, for every stop s: which panorama it shows, how far that
// panorama is rotated, and where on the travel line the seam to stop s + 1
// sits. Before the first stop and after the last there are no seams: you can
// keep turning, and you stay where you are.
const FIRST_SEAM = 110 * DEG; // the first seam is at least this far to the right of where you start

function journeyRoute(stops) {
  const m = stops.length;
  const node = (s) => graph.nodes[stops[clamp(s, 0, m - 1)].node];
  // Panorama heading = travel + offset. The journey opens on the first
  // panorama's best view.
  const offsets = [node(0).best * DEG];
  const seams = [];
  for (let s = 0; s < m - 1; s++) {
    const from = s === 0 ? FIRST_SEAM : seams[s - 1] + MIN_DWELL * DEG;
    seams.push(from + mod(stops[s].exit * DEG - offsets[s] - from, TAU));
    offsets.push(mod(stops[s].entry * DEG - seams[s], TAU));
  }
  return {
    length: m,
    pano: node,
    stop: (s) => stops[clamp(s, 0, m - 1)],
    offset: (s) => offsets[clamp(s, 0, m - 1)],
    seamAfter: (s) => (s < 0 ? -FAR : s >= m - 1 ? FAR : seams[s]),
    // Where a stop begins and ends for the itinerary strip, which needs
    // finite numbers at both ends of the trip.
    startOf: (s) => (s <= 0 ? (m > 1 ? seams[0] : TAU) - TAU : seams[s - 1]),
    endOf: (s) => (s >= m - 1 ? (m > 1 ? seams[m - 2] : -TAU) + TAU : seams[s]),
  };
}

let route = null;
let cursor = 0; // stop under the view centre, kept between frames

function stopAt(travel) {
  while (travel >= route.seamAfter(cursor)) cursor++;
  while (travel < route.seamAfter(cursor - 1)) cursor--;
  return cursor;
}
const stopCentre = (s) => (route.startOf(s) + route.endOf(s)) / 2;

function setRoute(stops) {
  route = journeyRoute(stops);
  cursor = 0;
  state.travel = 0;
  state.pitch = 0;
  turn = null;
  shownStop = null;
  seamFits.clear();
  ribbonStops.forEach((stop) => (stop.segment = null));
}

// ---- textures --------------------------------------------------------------

const loader = new THREE.TextureLoader();
const cache = new Map(); // id -> { texture, ready }
const MAX_TEXTURES = coarse.matches ? 5 : 8;

function textureFor(pano) {
  let entry = cache.get(pano.id);
  if (!entry) {
    entry = { texture: null, ready: false };
    cache.set(pano.id, entry);
    loader.load(`${PANO_BASE}/${pano.id}.jpg`, (texture) => {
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

// A panorama's depth map (scripts/depth.mjs), asked for only in a headset.
// Until it arrives, or if there is none, the panorama is drawn flat.
function depthFor(pano) {
  const entry = cache.get(pano.id);
  if (!entry) return flat;
  if (!entry.depth) {
    entry.depth = {};
    loader.load(
      `${PANO_BASE}/depth/${pano.id}.png`,
      (texture) => {
        texture.wrapS = THREE.RepeatWrapping;
        texture.generateMipmaps = false;
        texture.minFilter = THREE.LinearFilter;
        entry.depth.texture = texture;
      },
      undefined,
      () => {} // no depth map yet: it stays flat
    );
  }
  return entry.depth.texture ?? flat;
}

function evict(keep) {
  if (cache.size <= MAX_TEXTURES) return;
  for (const [id, entry] of cache) {
    if (cache.size <= MAX_TEXTURES) break;
    if (keep.has(id) || !entry.ready) continue;
    entry.texture.dispose();
    entry.depth?.texture?.dispose();
    cache.delete(id);
  }
}

// The fitted shape and colour match of each seam, worked out once both of its
// panoramas have loaded.
const seamFits = new Map(); // seam index -> { curve: DataTexture, gainA, gainB }
const ONE = new THREE.Vector3(1, 1, 1);

function seamFit(k) {
  if (k < 0 || k >= route.length - 1) return null;
  let fit = seamFits.get(k);
  if (fit) return fit;
  const a = cache.get(route.pano(k).id);
  const b = cache.get(route.pano(k + 1).id);
  if (!a?.ready || !b?.ready) return null;
  try {
    const { curve, gainA, gainB } = fitSeam(a.texture.image, route.stop(k).exit, b.texture.image, route.stop(k).entry);
    const bytes = Uint8Array.from(curve, (deg) => Math.round(clamp(deg / SEAM_REACH, -1, 1) * 127 + 128));
    const texture = new THREE.DataTexture(bytes, 1, SEAM_ROWS, THREE.RedFormat);
    texture.minFilter = texture.magFilter = THREE.LinearFilter;
    texture.needsUpdate = true;
    fit = { curve: texture, gainA: new THREE.Vector3(...gainA), gainB: new THREE.Vector3(...gainB) };
  } catch (error) {
    console.warn('Could not fit seam', error);
    fit = { curve: straight, gainA: ONE, gainB: ONE };
  }
  seamFits.set(k, fit);
  return fit;
}

// ---- elements --------------------------------------------------------------

const $ = (id) => document.getElementById(id);
const ui = {
  kicker: $('kicker'),
  place: $('place'),
  meta: $('meta'),
  status: $('status'),
  credit: $('credit'),
  next: $('next'),
  nextLabel: $('nextLabel'),
  nextPlace: $('nextPlace'),
  nextDone: document.querySelector('#next .done'),
  crossing: $('crossing'),
  ribbon: $('ribbon'),
  ticks: document.querySelector('#ribbon .ticks'),
  stops: document.querySelector('#ribbon .stops'),
  tuneToggle: $('tuneToggle'),
  tuning: $('tuning'),
  xrayToggle: $('xrayToggle'),
  xray: $('xray'),
  showSeams: $('showSeams'),
  autoRotate: $('autoRotate'),
  curved: $('curved'),
  matchColour: $('matchColour'),
  sweep: $('sweep'),
  depth: $('depth'),
  look: $('look'),
  lookName: $('lookName'),
  replan: $('replan'),
  arrival: $('arrival'),
  arrivalPlace: $('arrivalPlace'),
  arrivalFacts: $('arrivalFacts'),
  cut: $('cut'),
};

function stored(key) {
  try {
    return localStorage.getItem(key);
  } catch {
    return null; // private windows may refuse storage
  }
}

const cityOf = (pano) => graph.cities[pano.city];
// A panorama is only named after its landmark when it is close enough to see it.
const landmarkOf = (pano) => (pano.landmark && pano.landmarkMetres <= 320 ? pano.landmark : '');
const km = (value) => `${Math.round(value).toLocaleString()} km`;

function hoursApart(fromCity, toCity) {
  const a = zoneOffset(fromCity.tz);
  const b = zoneOffset(toCity.tz);
  if (a === null || b === null) return '';
  const hours = (b - a) / 60;
  if (hours === 0) return 'same time';
  const text = Number.isInteger(hours) ? Math.abs(hours) : Math.abs(hours).toFixed(1);
  return `${text} h ${hours > 0 ? 'ahead' : 'behind'}`;
}

// ---- looks -----------------------------------------------------------------

function setLook(index) {
  state.look = mod(index, LOOKS.length);
  const look = LOOKS[state.look];
  const u = material.uniforms;
  u.uContrast.value = look.contrast;
  u.uSaturation.value = look.saturation;
  u.uWarm.value.set(...look.warm);
  u.uShadow.value.set(...look.shadow);
  u.uHighlight.value.set(...look.highlight);
  u.uVignette.value = look.vignette;
  u.uGrain.value = look.grain;
  u.uFade.value = look.fade;
  ui.lookName.textContent = look.name;
  try {
    localStorage.setItem('worldwalk.look', look.name);
  } catch {
    // Private windows may refuse storage; the look just won't be remembered.
  }
}
ui.look.addEventListener('click', () => setLook(state.look + 1));

// ---- moving between stops --------------------------------------------------

const wait = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
let cutting = false;

async function throughBlack(change) {
  if (cutting) return;
  cutting = true;
  ui.cut.classList.add('on');
  await wait(reducedMotion.matches ? 0 : 320);
  await change();
  ui.cut.classList.remove('on');
  cutting = false;
}

// Near stops are reached by turning there; far ones would mean spinning
// through many places, so those dip to black and cut instead.
function travelToSegment(k) {
  const from = stopAt(state.travel);
  const steps = Math.abs(k - from);
  if (steps === 0 || cutting) return;
  ui.autoRotate.checked = false;
  // Aim just inside the stop, so its seam has fully passed.
  const target = k > from ? route.startOf(k) + 50 * DEG : route.endOf(k) - 50 * DEG;
  if (steps <= 2 && !reducedMotion.matches) {
    turn = { from: state.travel, to: target, start: performance.now(), duration: 1500 + 900 * steps };
    return;
  }
  turn = null;
  throughBlack(async () => {
    state.travel = stopCentre(k);
    const pano = route.pano(k);
    textureFor(pano);
    for (let i = 0; i < 80 && !cache.get(pano.id)?.ready; i++) await wait(50);
  });
}

// ---- input -----------------------------------------------------------------

const keys = new Set();
let drag = null;
// On a phone: hold it up and turn around (motion.js).
const motion = initMotion({
  button: document.getElementById('motion'),
  onEnable: () => (ui.autoRotate.checked = false),
});

canvas.addEventListener('pointerdown', (e) => {
  if (mode !== 'travel') return;
  drag = { x: e.clientX, y: e.clientY };
  turn = null;
  ui.autoRotate.checked = false;
  canvas.setPointerCapture(e.pointerId);
  canvas.classList.add('dragging');
});
canvas.addEventListener('pointermove', (e) => {
  if (!drag) return;
  const perPixel = state.fov / canvas.clientHeight;
  state.travel -= (e.clientX - drag.x) * perPixel;
  state.pitch = clamp(state.pitch + (e.clientY - drag.y) * perPixel, -40 * DEG, 75 * DEG);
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
    state.fov = clamp(state.fov * Math.exp(e.deltaY * 0.001), 35 * DEG, 95 * DEG);
  },
  { passive: false }
);

// The tuning drawer and the seam x-ray share a place: opening one closes the other.
function setTuning(open) {
  ui.tuning.hidden = !open;
  ui.tuneToggle.setAttribute('aria-expanded', String(open));
  if (open) setXray(false);
}
function setXray(open) {
  ui.xray.hidden = !open;
  ui.xrayToggle.setAttribute('aria-expanded', String(open));
  if (open) setTuning(false);
}
ui.tuneToggle.addEventListener('click', () => setTuning(ui.tuning.hidden));
ui.xrayToggle.addEventListener('click', () => setXray(ui.xray.hidden));

window.addEventListener('keydown', (e) => {
  const typing = e.target instanceof HTMLInputElement && e.target.type !== 'checkbox' && e.target.type !== 'radio';
  if (typing || e.metaKey || e.ctrlKey || e.altKey) return;
  const key = e.key.length === 1 ? e.key.toLowerCase() : e.key;
  if (key === 'l') return setLook(state.look + 1);
  if (key === 't') return setTuning(ui.tuning.hidden);
  if (key === 'x') return setXray(ui.xray.hidden);
  if (key === 'Escape') {
    setTuning(false);
    setXray(false);
    return;
  }
  if (mode !== 'travel') return;
  if (key === 'ArrowLeft' || key === 'ArrowRight') {
    keys.add(key);
    turn = null;
    e.preventDefault();
  } else if (key === 'n' || key === 'p') {
    // Turn straight to the next or previous seam.
    const k = stopAt(state.travel);
    const nearSeam = (s) => Math.abs(route.seamAfter(s) - state.travel) < 1 * DEG;
    const to = key === 'n' ? route.seamAfter(nearSeam(k) ? k + 1 : k) : route.seamAfter(nearSeam(k - 1) ? k - 2 : k - 1);
    if (Math.abs(to) >= FAR) return;
    ui.autoRotate.checked = false;
    turn = reducedMotion.matches ? ((state.travel = to), null) : { from: state.travel, to, start: performance.now(), duration: 1600 };
  } else if (key === ' ' && !(e.target instanceof HTMLButtonElement) && !(e.target instanceof HTMLInputElement)) {
    ui.autoRotate.checked = !ui.autoRotate.checked;
    e.preventDefault();
  }
});
window.addEventListener('keyup', (e) => keys.delete(e.key));
window.addEventListener('blur', () => keys.clear());

{
  const input = $('blend');
  const output = $('blendOut');
  const apply = () => {
    state.blend = Number(input.value) * DEG;
    output.textContent = `${input.value}°`;
  };
  input.addEventListener('input', apply);
  apply();
}
document.querySelectorAll('input[name="blendMode"]').forEach((radio) =>
  radio.addEventListener('change', () => {
    if (radio.checked) material.uniforms.uMultiband.value = radio.value === 'multiband' ? 1 : 0;
  })
);

// ---- itinerary strip ---------------------------------------------------------

// A fixed pool of thumbnails that is re-used as the trip slides past. Each one
// sits where its stop is on the travel line, so turning right pulls the next
// place in from the right until it reaches the needle.
const RIBBON_REACH = 4;
const ribbonStops = [];
let ribbonStandard = 0; // width in pixels of a stop you stay in for half a turn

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
    button.addEventListener('click', () => stop.segment !== null && travelToSegment(stop.segment));
    ui.stops.append(button);
    ribbonStops.push(stop);
  }
}

function updateRibbon(current) {
  // Half a turn is one standard thumbnail wide; a stop you stay in for longer
  // gets a proportionally longer thumbnail.
  // Measured on a slot that is showing (a hidden one has no height).
  const shown = ribbonStops.find((stop) => !stop.button.hidden);
  if (shown?.button.offsetHeight) ribbonStandard = shown.button.offsetHeight / 0.31;
  const standard = ribbonStandard;
  if (!standard) return;
  const gap = 8;
  const pxPerRad = (standard + gap) / Math.PI;
  ribbonStops.forEach((stop, i) => {
    // Slots keep their stop as long as possible so images are not reloaded.
    const k = current + mod(i - current, ribbonStops.length) - RIBBON_REACH;
    const exists = k >= 0 && k < route.length;
    if (stop.button.hidden === exists) stop.button.hidden = !exists;
    if (!exists) return void (stop.segment = null);
    if (stop.segment !== k) {
      stop.segment = k;
      const pano = route.pano(k);
      stop.img.src = `${PANO_BASE}/thumbs/${pano.id}.jpg`;
      stop.label.textContent = cityOf(pano).name;
      stop.button.setAttribute('aria-label', `Go to stop ${k + 1}: ${cityOf(pano).name}`);
    }
    const from = route.startOf(k);
    const width = Math.round((route.endOf(k) - from) * pxPerRad - gap);
    if (stop.width !== width) stop.button.style.width = `${(stop.width = width)}px`;
    const x = (from - state.travel) * pxPerRad + gap / 2;
    stop.button.style.transform = `translate3d(${x.toFixed(1)}px, 0, 0)`;
    stop.button.classList.toggle('current', k === current);
    stop.button.classList.toggle('passed', k < current);
  });
  // Ruler: one tick every 30 degrees, sliding with the view.
  const tick = 30 * DEG * pxPerRad;
  ui.ticks.style.setProperty('--tick', `${tick}px`);
  ui.ticks.style.backgroundPositionX = `calc(50% - ${mod(state.travel * pxPerRad, tick).toFixed(1)}px)`;
}

// ---- heads-up display --------------------------------------------------------

let shownStop = null;
let shownMeta = '';
let shownNext = '';
let arrived = false;
let crossingTimer = 0;

function kmSoFar(s) {
  let total = 0;
  for (let i = 1; i <= s; i++) total += distanceKm(route.pano(i - 1), route.pano(i));
  return total;
}

function announceCrossing(fromStop, toStop) {
  const from = route.pano(fromStop);
  const to = route.pano(toStop);
  const forward = toStop > fromStop;
  ui.crossing.querySelector('.leg').textContent = `${forward ? 'Arriving from' : 'Back from'} ${cityOf(from).name}`;
  ui.crossing.querySelector('.name').textContent = cityOf(to).name;
  ui.crossing.querySelector('.facts').textContent = [km(distanceKm(from, to)), hoursApart(cityOf(from), cityOf(to)), `${localTime(cityOf(to).tz)} local`]
    .filter(Boolean)
    .join('  ·  ');
  ui.crossing.classList.remove('show');
  void ui.crossing.offsetWidth; // restart the animation
  ui.crossing.classList.add('show');
  clearTimeout(crossingTimer);
  crossingTimer = setTimeout(() => ui.crossing.classList.remove('show'), 3200);
}

function updateHud(current) {
  const pano = route.pano(current);
  const city = cityOf(pano);

  if (current !== shownStop) {
    ui.kicker.textContent = mode === 'travel' ? landmarkOf(pano) || `Stop ${current + 1} of ${route.length}` : 'worldwalk';
    ui.place.textContent = city.name;
    if (shownStop !== null && mode === 'travel') {
      ui.place.classList.remove('arrive');
      void ui.place.offsetWidth; // restart the arrival animation
      ui.place.classList.add('arrive');
      announceCrossing(shownStop, current);
    }
    shownStop = current;
    ui.credit.textContent = pano.credit ? `Image: ${pano.credit}${pano.captured ? `, ${pano.captured.slice(0, 4)}` : ''}` : '';

    // Reaching the last stop ends the trip; turning back hides the card again.
    const atEnd = mode === 'travel' && route.length > 1 && current === route.length - 1;
    if (atEnd && !arrived) {
      arrived = true;
      const start = cityOf(route.pano(0));
      ui.arrivalPlace.textContent = city.name;
      ui.arrivalFacts.textContent =
        `${km(journey.km)} from ${start.name} through ${route.length - 2 === 1 ? '1 other city' : `${route.length - 2} other cities`}, ` +
        `in ${(state.travel / TAU).toFixed(1)} turns of your head.`;
      setTimeout(() => arrived && (ui.arrival.hidden = false), reducedMotion.matches ? 0 : 2600);
    } else if (!atEnd) {
      arrived = false;
      ui.arrival.hidden = true;
    }
  }

  let meta = '';
  if (mode === 'travel') {
    const start = cityOf(route.pano(0));
    const flown = kmSoFar(current);
    meta = [
      city.tz ? `${localTime(city.tz)} local` : '',
      current > 0 && city !== start ? `${hoursApart(start, city)} of ${start.name}`.replace('same time of', 'same time as') : '',
      flown >= 1 ? `${km(flown)} travelled` : '',
    ]
      .filter(Boolean)
      .join('  ·  ');
  }
  if (meta !== shownMeta) ui.meta.textContent = shownMeta = meta;

  // How far to turn, and where it leads.
  const hasNext = mode === 'travel' && current < route.length - 1;
  if (ui.next.hidden === hasNext) ui.next.hidden = !hasNext;
  if (hasNext) {
    const left = route.seamAfter(current) - state.travel;
    const whole = route.seamAfter(current) - Math.max(route.startOf(current), route.seamAfter(current) - TAU);
    const label = `${Math.max(0, Math.round(left / DEG))}° to `;
    if (label !== shownNext) ui.nextLabel.textContent = shownNext = label;
    const name = cityOf(route.pano(current + 1)).name;
    if (ui.nextPlace.textContent !== name) ui.nextPlace.textContent = name;
    ui.nextDone.style.strokeDashoffset = String(100 * clamp(left / whole, 0, 1));
  }

  const loading = !cache.get(pano.id)?.ready;
  if (loading !== (ui.status.textContent !== '')) ui.status.textContent = loading ? 'Loading panorama…' : '';
}

// The page's title and turn chip cannot be seen from inside a headset; this
// is the same information for the text written into the scene there.
function headsetLines(current) {
  const pano = route.pano(current);
  const lines = { kicker: landmarkOf(pano) || `Stop ${current + 1} of ${route.length}`, place: cityOf(pano).name, next: '' };
  if (current < route.length - 1) {
    // In steps of 5° so the text is not redrawn on every frame of a turn.
    const left = 5 * Math.round(Math.max(0, route.seamAfter(current) - state.travel) / DEG / 5);
    lines.next = `Turn right  ·  ${left}° to ${cityOf(route.pano(current + 1)).name}`;
  } else if (route.length > 1 && journey) {
    lines.next = `You have arrived  ·  ${km(journey.km)} from ${cityOf(route.pano(0)).name}`;
  }
  return lines;
}

// ---- frame -----------------------------------------------------------------

function resize() {
  // A headset sets its own size; the canvas must not change while it presents.
  if (renderer.xr.isPresenting) return;
  const { clientWidth: w, clientHeight: h } = canvas;
  const ratio = renderer.getPixelRatio();
  if (canvas.width !== Math.round(w * ratio) || canvas.height !== Math.round(h * ratio)) {
    renderer.setSize(w, h, false);
  }
  material.uniforms.uAspect.value = w / h;
}

const easeInOut = (t) => (t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2);
let last = performance.now();
let dim = 0.5;

// The seam the view is nearest, for the x-ray: which panoramas meet, where, at
// what cost, and the pictures themselves once both have loaded.
let xray = null;
function updateXray(k) {
  if (!xray) return;
  if (mode !== 'travel' || route.length < 2) return xray.update(null);
  const from = route.stop(k);
  const imageOf = (pano) => {
    const entry = cache.get(pano.id);
    return entry?.ready ? entry.texture.image : null;
  };
  xray.update({
    key: `${search}:${from.node}:${route.stop(k + 1).node}:${from.exit}:${from.entry}`,
    a: from.node,
    b: route.stop(k + 1).node,
    exit: from.exit,
    entry: from.entry,
    cost: from.cost,
    mode: search,
    number: k + 1,
    count: route.length - 1,
    imageA: imageOf(route.pano(k)),
    imageB: imageOf(route.pano(k + 1)),
  });
}

// Driven by the renderer's animation loop, which is the headset's own frame
// loop while presenting (the page's requestAnimationFrame stops then).
function render(now, xrFrame) {
  const dt = clamp((now - last) / 1000, 0, 0.1);
  last = now;

  // In a headset, turning your head is travelling: it moves the travel line
  // exactly as far as the head turned, so the picture stays fixed in the room.
  let turned = xr.update(xrFrame, dt);
  // Turning the phone moves the travel line the same way, once a trip is under way.
  const phoneTurned = motion.update(dt);
  if (motion.active && !xr.active && mode === 'travel') {
    turned += phoneTurned;
    state.pitch = clamp(motion.pitch, -40 * DEG, 75 * DEG);
  }
  if (turn) {
    turn.from += turned;
    turn.to += turned;
    const t = Math.min((now - turn.start) / turn.duration, 1);
    state.travel = turn.from + (turn.to - turn.from) * easeInOut(t);
    if (t === 1) turn = null;
  } else {
    let rate = 0;
    if (keys.has('ArrowRight')) rate += 60;
    if (keys.has('ArrowLeft')) rate -= 60;
    // Turning the world for someone in a headset makes them queasy, so neither
    // the backdrop drift nor auto-turn runs there.
    if (!xr.active) {
      if (mode === 'plan' && !reducedMotion.matches) rate += 4; // the backdrop drifts while you plan
      else if (ui.autoRotate.checked && !drag) rate += 14;
    }
    state.travel += rate * DEG * dt + turned;
  }

  resize();

  // The seam nearest the view centre: stop k is before it, k + 1 after.
  const current = stopAt(state.travel);
  const toNext = route.seamAfter(current) - state.travel;
  const fromPrevious = state.travel - route.seamAfter(current - 1);
  const k = toNext <= fromPrevious ? current : current - 1;
  const seamHeading = route.seamAfter(k);
  const before = route.pano(k);
  const after = route.pano(k + 1);
  const fit = seamFit(k);
  // Narrow screens see less of the scene, so the seam's approach is shorter.
  const aspect = material.uniforms.uAspect.value;
  const halfView = xr.active ? 50 * DEG : Math.atan(Math.tan(state.fov / 2) * aspect); // headsets see about 100° across
  const FLIGHT = clamp(halfView * 0.95, 18 * DEG, 48 * DEG);
  const crossed = clamp((FLIGHT - (seamHeading - state.travel)) / (2 * FLIGHT), 0, 1);

  const u = material.uniforms;
  u.uPanoA.value = textureFor(before);
  u.uPanoB.value = textureFor(after);
  u.uOffsetA.value = route.offset(k);
  u.uOffsetB.value = route.offset(k + 1);
  u.uYaw.value = mod(state.travel, TAU);
  u.uPitch.value = state.pitch;
  u.uTanHalfFov.value = Math.tan(state.fov / 2);
  u.uSeam.value = clamp(seamHeading - state.travel, -FAR, FAR);
  u.uBlend.value = state.blend;
  u.uShowSeam.value = ui.showSeams.checked || !ui.xray.hidden ? 1 : 0;
  u.uCurve.value = fit && ui.curved.checked ? fit.curve : straight;
  u.uGainA.value = fit && ui.matchColour.checked ? fit.gainA : ONE;
  u.uGainB.value = fit && ui.matchColour.checked ? fit.gainB : ONE;
  u.uSweep.value = ui.sweep.checked && mode === 'travel' ? 0.14 * Math.sin(Math.PI * crossed) ** 2 : 0;
  u.uTime.value = now / 1000;
  // The planner sits over a dimmed picture; the journey gets the full one.
  dim += ((mode === 'plan' ? 0.42 : 1) - dim) * Math.min(1, dt * 4);
  u.uDim.value = dim;

  // Warm the neighbours so the next seam is ready before it is visible.
  const keep = new Set([before.id, after.id]);
  for (const n of [k - 1, k + 2]) {
    const pano = route.pano(n);
    keep.add(pano.id);
    textureFor(pano);
  }
  evict(keep);

  if (xr.active) {
    u.uDepthA.value = depthFor(before);
    u.uDepthB.value = depthFor(after);
    u.uParallax.value = ui.depth.checked ? 1 : 0;
    xr.show(mode === 'travel' ? headsetLines(current) : null);
    renderer.render(xr.scene, xr.camera);
    xr.spectate();
  } else {
    renderer.render(scene, camera);
  }

  updateHud(current);
  if (!ui.xray.hidden) updateXray(k);
  if (mode === 'travel') {
    updateRibbon(current);
    // The map's flight is tied to the seam: it leaves as the seam comes into
    // view on the right and lands as the seam leaves on the left.
    const compass = (pano, s) => (pano.heading ?? 0) + (state.travel + route.offset(s)) / DEG;
    map?.update({
      from: before,
      to: after,
      t: crossed * crossed * (3 - 2 * crossed),
      bearingFrom: compass(before, k),
      bearingTo: compass(after, k + 1),
      stop: current,
    });
  }
}

// For poking at the viewer from the browser console while developing.
// `worldwalk.vr(yaw, pitch, [x, y, z])` draws the headset's view on the
// screen, with the head turned yaw degrees right and pitch degrees up, and
// leaning [x, y, z] metres from where the panorama was taken;
// `worldwalk.vr(null)` ends it.
if (import.meta.env.DEV) {
  window.worldwalk = {
    state,
    render,
    route: () => route,
    xr,
    motion,
    vr: (yaw, pitch, at) => xr.preview(yaw, pitch, state.fov / DEG, canvas.clientWidth / canvas.clientHeight, at),
  };
}

// ---- trips -------------------------------------------------------------------

function setMode(next) {
  mode = next;
  document.body.classList.toggle('planning', mode === 'plan');
  document.body.classList.toggle('travelling', mode === 'travel');
  map?.setMode(mode);
}

// The planner's backdrop: one city's best panorama, drifting.
function showBackdrop(cityIndex) {
  journey = null;
  setRoute([{ node: graph.cities[cityIndex].hero }]);
}

function begin(trip) {
  // The address names the trip, so it can be shared or reloaded.
  const names = new URLSearchParams({ from: graph.cities[trip.from].name, to: graph.cities[trip.to].name });
  const chosen = document.querySelector('fieldset[data-search] input:checked')?.value;
  if (chosen && chosen !== 'both') names.set('search', chosen);
  history.replaceState(null, '', `?${names}`);
  throughBlack(async () => {
    journey = trip;
    arrived = false;
    ui.arrival.hidden = true;
    setRoute(trip.stops);
    const first = route.pano(0);
    textureFor(first);
    textureFor(route.pano(1));
    map?.setJourney(trip.stops.map((stop) => graph.nodes[stop.node]));
    setMode('travel');
    for (let i = 0; i < 80 && !cache.get(first.id)?.ready; i++) await wait(50);
  });
}

async function start() {
  graph = await fetch('/graph.json')
    .then((r) => (r.ok ? r.json() : null))
    .catch(() => null);
  if (!graph?.nodes?.length) {
    document.body.classList.remove('planning');
    ui.status.textContent = 'No journey graph found. Run "npm run prepare-data", "npm run embed" and "npm run build-graph", then reload.';
    return;
  }
  // The graph holds one set of seams per way of scoring them. `search` says
  // which is in use; the panoramas are the same in all of them.
  const SEARCHES = { both: 'Both', clip: 'CLIP', dino: 'DINO', pixels: 'Pixels' };
  const available = Object.keys(SEARCHES).filter((name) => graph.modes?.[name]);
  const planners = new Map();
  const plannerFor = (name) => {
    if (!planners.has(name)) planners.set(name, createPlanner(graph.modes ? { ...graph, ...graph.modes[name] } : graph));
    return planners.get(name);
  };
  const wantedSearch = new URLSearchParams(location.search).get('search') ?? stored('worldwalk.search');
  search = available.includes(wantedSearch) ? wantedSearch : available[0];
  planner = plannerFor(search);
  xray = initXray({ panel: ui.xray, graph, thumb: (node) => `${PANO_BASE}/thumbs/${graph.nodes[node].id}.jpg` });

  setLook(Math.max(0, LOOKS.findIndex((look) => look.name === stored('worldwalk.look'))));

  const featured = Math.floor(Math.random() * graph.cities.length);
  showBackdrop(featured);
  buildRibbon();
  renderer.setAnimationLoop(render);

  let resumeFrom = null; // set while planning the next leg from where you stand
  let backdropCity = featured;
  const planning = initPlanner({
    graph,
    planner: { plan: (...args) => planner.plan(...args) },
    thumb: (node) => `${PANO_BASE}/thumbs/${graph.nodes[node].id}.jpg`,
    onPreview: (trip, fromCity) => {
      // The backdrop is the chosen start city (unless you are standing somewhere already).
      if (fromCity !== null && fromCity !== backdropCity && mode === 'plan' && resumeFrom === null) showBackdrop((backdropCity = fromCity));
      map?.showPlan(trip ? trip.stops.map((stop) => graph.nodes[stop.node]) : null);
    },
    onSelection: (from, to) => map?.setSelection(from, to),
    onStart: begin,
  });

  // Carrying on from the place you ended in, or starting over.
  const replan = (fromHere) =>
    throughBlack(async () => {
      const here = route.stop(stopAt(state.travel)).node;
      ui.arrival.hidden = true;
      resumeFrom = fromHere ? here : null;
      setMode('plan');
      planning.reset(fromHere ? { fromCity: graph.nodes[here].city, startNode: here } : {});
      setRoute([{ node: here }]);
    });
  ui.replan.addEventListener('click', () => {
    history.replaceState(null, '', location.pathname);
    replan(false);
  });
  $('onward').addEventListener('click', () => replan(true));
  $('stay').addEventListener('click', () => (ui.arrival.hidden = true));

  // Choosing how seams are matched: the same control in the planner and in
  // the tuning drawer. On a journey it re-plans the same trip with the new seams.
  const searchRadios = [];
  document.querySelectorAll('fieldset[data-search]').forEach((fieldset, index) => {
    if (available.length < 2) return;
    const legend = document.createElement('legend');
    legend.textContent = 'Match streets by';
    fieldset.append(legend);
    for (const name of available) {
      const label = document.createElement('label');
      const radio = document.createElement('input');
      radio.type = 'radio';
      radio.name = `search${index}`;
      radio.value = name;
      radio.checked = name === search;
      const text = document.createElement('span');
      text.textContent = SEARCHES[name];
      label.append(radio, text);
      fieldset.append(label);
      searchRadios.push(radio);
      radio.addEventListener('change', () => {
        if (!radio.checked || name === search) return;
        search = name;
        planner = plannerFor(search);
        searchRadios.forEach((other) => (other.checked = other.value === search));
        try {
          localStorage.setItem('worldwalk.search', search);
        } catch {
          // Not remembered, that is all.
        }
        if (mode === 'travel' && journey) {
          const trip = planner.plan(journey.from, journey.to);
          if (trip) begin(trip);
        } else {
          planning.refresh();
        }
      });
    }
  });

  // A link such as ?from=Paris&to=Kyoto opens straight into that trip.
  const asked = new URLSearchParams(location.search);
  const named = (key) => graph.cities.findIndex((city) => city.name.toLowerCase() === (asked.get(key) ?? '').toLowerCase());
  if (named('from') !== -1 && named('to') !== -1 && named('from') !== named('to')) {
    const trip = planner.plan(named('from'), named('to'));
    if (trip) begin(trip);
  }

  // The globe loads in the background so it never holds up the viewer.
  initMap(graph, { onPickCity: (city) => planning.pick(city) })
    .then((ready) => {
      map = ready;
      map?.setMode(mode);
      planning.mapReady(Boolean(map));
    })
    .catch((error) => {
      console.error('Map failed to load', error);
      planning.mapReady(false);
    });
}

start();
