// Gives every panorama a depth map, so a headset can show it in 3D: each eye
// sees the street from its own position, and leaning moves you through it.
//
// Depth Anything V2, a monocular depth network, is made for ordinary photos,
// so each panorama is cut into TILES overlapping perspective views (a ring of
// eight at the horizon, four looking up, four looking down). Its answer for
// a view is relative inverse depth: right up to an unknown scale of its own
// (zero already means infinitely far: it gives the sky exactly 0). So each
// view needs only a scale:
//   - where two views overlap they must agree, which fixes how their scales
//     compare, and
//   - the ground below the camera lies CAMERA_HEIGHT metres down, which fixes
//     the scale of them all and turns the whole panorama metric.
// The aligned views are feathered back into one equirectangular map.
//
//   public/panos/depth/<id>.png   inverse depth, 1 / metres, 0 = infinitely far,
//                                 255 = MAX_DISPARITY; same layout as the panorama
//   data/depth-preview/<id>.jpg   with --preview: panorama over its depth, to check by eye
//
// Runs on the CPU, a few seconds a panorama; the model (about 100 MB) is
// fetched from Hugging Face the first time. Maps that exist are kept, so a
// rerun only does new panoramas.
//
//   npm run depth                      every panorama in graph.json whose image is here
//   npm run depth -- <id> <id> ...     just these
//   npm run depth -- --preview --force

import fs from 'node:fs';
import path from 'node:path';
import { createRequire } from 'node:module';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { pipeline, RawImage } from '@huggingface/transformers';

// transformers.js brings its own, newer sharp. Windows cannot load two
// versions of sharp's native library into one process, so use that same copy.
const sharpPath = createRequire(import.meta.resolve('@huggingface/transformers')).resolve('sharp');
const sharp = (await import(pathToFileURL(sharpPath).href)).default;

const MODEL = process.env.DEPTH_MODEL ?? 'onnx-community/depth-anything-v2-small';
// Where the model runs. On a Mac, webgpu was twice as fast as the CPU but failed
// on one panorama, and coreml hung, so the CPU is the default.
const DEVICE = process.env.DEPTH_DEVICE ?? 'cpu';
export const MAX_DISPARITY = 1 / 0.75; // nearest depth kept, as 1 / metres
const CAMERA_HEIGHT = 2.0; // metres: Mapillary panoramas come from car roofs, helmets and backpacks
const SIZE = 518; // the model's own input size
const OUT_W = 1024, OUT_H = 512;
const SRC_W = 2048, SRC_H = 1024;
const DEG = Math.PI / 180;

// [pitch, field of view, yaws], in degrees.
const RINGS = [
  [0, 90, [0, 45, 90, 135, 180, 225, 270, 315]],
  [55, 100, [0, 90, 180, 270]],
  [-55, 100, [45, 135, 225, 315]],
];
export const TILES = RINGS.flatMap(([pitch, fov, yaws]) => yaws.map((yaw) => ({ yaw: yaw * DEG, pitch: pitch * DEG, tan: Math.tan((fov * DEG) / 2) })));

// The view's axes. Longitude is measured as in the panorama image: 0 at its
// centre, increasing to the right, so a direction (x, y, z) has longitude
// atan2(x, z) and latitude atan2(y, hypot(x, z)).
for (const t of TILES) {
  const cy = Math.cos(t.yaw), sy = Math.sin(t.yaw), cp = Math.cos(t.pitch), sp = Math.sin(t.pitch);
  t.f = [sy * cp, sp, cy * cp]; // forward
  t.r = [cy, 0, -sy]; // right
  t.u = [-sy * sp, cp, -cy * sp]; // up
}

const direction = (lon, lat) => [Math.sin(lon) * Math.cos(lat), Math.sin(lat), Math.cos(lon) * Math.cos(lat)];

// Where direction d lands in tile t, in [-1, 1] across the view, or null.
function project(t, d) {
  const z = d[0] * t.f[0] + d[1] * t.f[1] + d[2] * t.f[2];
  if (z <= 1e-6) return null;
  const x = (d[0] * t.r[0] + d[1] * t.r[1] + d[2] * t.r[2]) / z / t.tan;
  const y = (d[0] * t.u[0] + d[1] * t.u[1] + d[2] * t.u[2]) / z / t.tan;
  return Math.abs(x) <= 1 && Math.abs(y) <= 1 ? [x, y] : null;
}

// Bilinear sample of a single-channel SIZE x SIZE map at view coordinates (x, y).
function sampleTile(map, x, y) {
  const fx = Math.min(SIZE - 1.001, Math.max(0, ((x + 1) / 2) * SIZE - 0.5));
  const fy = Math.min(SIZE - 1.001, Math.max(0, ((1 - y) / 2) * SIZE - 0.5));
  const x0 = fx | 0, y0 = fy | 0, ax = fx - x0, ay = fy - y0;
  const i = y0 * SIZE + x0;
  return (map[i] * (1 - ax) + map[i + 1] * ax) * (1 - ay) + (map[i + SIZE] * (1 - ax) + map[i + SIZE + 1] * ax) * ay;
}

// Cuts tile t out of the equirectangular RGB image, bilinearly.
export function renderTile(src, t) {
  const out = new Uint8ClampedArray(SIZE * SIZE * 3);
  for (let y = 0; y < SIZE; y++) {
    const py = (1 - (2 * (y + 0.5)) / SIZE) * t.tan;
    for (let x = 0; x < SIZE; x++) {
      const px = ((2 * (x + 0.5)) / SIZE - 1) * t.tan;
      const d = [t.f[0] + px * t.r[0] + py * t.u[0], t.f[1] + px * t.r[1] + py * t.u[1], t.f[2] + px * t.r[2] + py * t.u[2]];
      const lon = Math.atan2(d[0], d[2]);
      const lat = Math.atan2(d[1], Math.hypot(d[0], d[2]));
      const sx = (lon / (2 * Math.PI) + 0.5) * SRC_W - 0.5;
      const sy = Math.min(SRC_H - 1.001, Math.max(0, (0.5 - lat / Math.PI) * SRC_H - 0.5));
      const x0 = Math.floor(sx), y0 = sy | 0, ax = sx - x0, ay = sy - y0;
      const xa = ((x0 % SRC_W) + SRC_W) % SRC_W, xb = (xa + 1) % SRC_W;
      for (let c = 0; c < 3; c++) {
        const p = (xx, yy) => src[(yy * SRC_W + xx) * 3 + c];
        out[(y * SIZE + x) * 3 + c] = (p(xa, y0) * (1 - ax) + p(xb, y0) * ax) * (1 - ay) + (p(xa, y0 + 1) * (1 - ax) + p(xb, y0 + 1) * ax) * ay;
      }
    }
  }
  return out;
}

// Solves the small symmetric system N x = v by Gaussian elimination.
function solve(N, v) {
  const n = v.length;
  const a = N.map((row, i) => [...row, v[i]]);
  for (let c = 0; c < n; c++) {
    let p = c;
    for (let r = c + 1; r < n; r++) if (Math.abs(a[r][c]) > Math.abs(a[p][c])) p = r;
    [a[c], a[p]] = [a[p], a[c]];
    for (let r = c + 1; r < n; r++) {
      const f = a[r][c] / a[c][c];
      for (let k = c; k <= n; k++) a[r][k] -= f * a[c][k];
    }
  }
  const x = new Array(n).fill(0);
  for (let r = n - 1; r >= 0; r--) {
    let s = a[r][n];
    for (let k = r + 1; k < n; k++) s -= a[r][k] * x[k];
    x[r] = s / a[r][r];
  }
  return x;
}

// The scale of every tile: disparity = s * prediction.
export function align(maps) {
  const n = TILES.length;
  // Sample directions, about two degrees apart, and what each tile says there.
  const samples = [];
  for (let j = 0; j < 90; j++) {
    const lat = (90 - (j + 0.5) * 2) * DEG;
    const count = Math.max(4, Math.round(180 * Math.cos(lat)));
    for (let i = 0; i < count; i++) {
      const lon = ((i + 0.5) / count) * 2 * Math.PI - Math.PI;
      const d = direction(lon, lat);
      const seen = [];
      TILES.forEach((t, k) => {
        const at = project(t, d);
        if (at) seen.push([k, sampleTile(maps[k], at[0], at[1])]);
      });
      samples.push({ lat, seen });
    }
  }
  const isGround = (lat) => lat < -18 * DEG && lat > -55 * DEG;
  const groundAt = (lat) => Math.sin(-lat) / CAMERA_HEIGHT;
  const median = (xs) => xs.sort((p, q) => p - q)[xs.length >> 1];

  // 1. How the tiles' scales compare, from where they overlap. In logarithms
  // a ratio is a difference, so no answer is favoured for being small. Sky
  // (0 in both) says nothing and is left out; the scales' mean log is 0.
  // Overlaps that disagree badly (a thin pole seen by one view only) are
  // reweighted away.
  const pairs = [];
  for (const { seen } of samples)
    for (let a = 0; a < seen.length; a++)
      for (let b = a + 1; b < seen.length; b++) {
        const [i, p] = seen[a], [j, q] = seen[b];
        if (p > 0.05 && q > 0.05) pairs.push([i, j, Math.log(q / p)]);
      }
  let x = new Array(n).fill(0);
  for (let round = 0; round < 3; round++) {
    const N = Array.from({ length: n }, () => new Array(n).fill(1)); // the mean-log-0 row
    const v = new Array(n).fill(0);
    for (const [i, j, y] of pairs) {
      const r = x[i] - x[j] - y;
      const w = round === 0 ? 1 : 1 / (1 + (r / 0.2) ** 2);
      N[i][i] += w, N[j][j] += w, N[i][j] -= w, N[j][i] -= w;
      v[i] += w * y, v[j] -= w * y;
    }
    x = solve(N, v);
  }

  // 2. One scale for the whole panorama, from the ground band: the median
  // over all its samples, so cars, walls and people standing there are
  // simply outvoted by the road.
  const ratios = [];
  for (const { lat, seen } of samples)
    if (isGround(lat)) for (const [k, p] of seen) if (p > 0.05) ratios.push(groundAt(lat) / (Math.exp(x[k]) * p));
  const scale = median(ratios);
  align.groundError = median(ratios.map((ratio) => Math.abs(scale / ratio - 1)));
  return x.map((logScale) => scale * Math.exp(logScale));
}

// Feathers the aligned tiles into one equirectangular map of inverse depth.
export function stitch(maps, fits) {
  const out = new Float32Array(OUT_W * OUT_H);
  for (let y = 0; y < OUT_H; y++) {
    const lat = (0.5 - (y + 0.5) / OUT_H) * Math.PI;
    for (let x = 0; x < OUT_W; x++) {
      const lon = ((x + 0.5) / OUT_W - 0.5) * 2 * Math.PI;
      const d = direction(lon, lat);
      let sum = 0, weight = 0;
      TILES.forEach((t, k) => {
        const at = project(t, d);
        if (!at) return;
        const w = (1 - Math.max(Math.abs(at[0]), Math.abs(at[1]))) ** 2 + 1e-6;
        sum += w * fits[k] * sampleTile(maps[k], at[0], at[1]);
        weight += w;
      });
      out[y * OUT_W + x] = weight > 0 ? Math.min(MAX_DISPARITY, Math.max(0, sum / weight)) : 0;
    }
  }
  return out;
}

// A perceptual colour map for the preview: far is dark blue, near is yellow.
function colour(v) {
  const stops = [[13, 8, 135], [126, 3, 168], [204, 71, 120], [248, 149, 64], [240, 249, 33]];
  const f = Math.min(0.999, Math.max(0, v)) * (stops.length - 1);
  const i = f | 0, a = f - i;
  return stops[i].map((c, k) => c + (stops[i + 1][k] - c) * a);
}

async function main() {
  const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
  const args = process.argv.slice(2);
  const preview = args.includes('--preview');
  const force = args.includes('--force');
  const named = args.filter((a) => !a.startsWith('--'));
  const panosDir = path.join(root, 'public', 'panos');
  const depthDir = path.join(panosDir, 'depth');
  const previewDir = path.join(root, 'data', 'depth-preview');
  fs.mkdirSync(depthDir, { recursive: true });
  if (preview) fs.mkdirSync(previewDir, { recursive: true });

  let ids = named;
  if (!ids.length) {
    const graph = JSON.parse(fs.readFileSync(path.join(root, 'public', 'graph.json'), 'utf8'));
    ids = graph.nodes.map((node) => node.id);
  }
  const todo = ids.filter((id) => fs.existsSync(path.join(panosDir, `${id}.jpg`)) && (force || !fs.existsSync(path.join(depthDir, `${id}.png`))));
  console.log(`${ids.length} panoramas, ${todo.length} to do with ${MODEL}`);
  if (!todo.length) return;

  const estimate = await pipeline('depth-estimation', MODEL, { dtype: 'fp32', device: DEVICE });
  const started = Date.now();
  const failed = [];
  for (const [index, id] of todo.entries()) {
    // One unreadable image should not end a run of hours: note it and go on.
    try {
      await one(id, index);
    } catch (error) {
      failed.push(id);
      console.error(`  ${index + 1}/${todo.length} ${id}  failed: ${error.message}`);
    }
  }
  if (failed.length) {
    console.error(`${failed.length} failed: ${failed.join(' ')}`);
    process.exitCode = 1;
  }

  async function one(id, index) {
    const src = await sharp(path.join(panosDir, `${id}.jpg`)).resize(SRC_W, SRC_H, { fit: 'fill' }).removeAlpha().raw().toBuffer();
    const images = TILES.map((t) => new RawImage(renderTile(src, t), SIZE, SIZE, 3));
    const maps = [];
    for (let i = 0; i < images.length; i += 8) {
      const results = await estimate(images.slice(i, i + 8));
      for (const { predicted_depth } of results) maps.push(predicted_depth.data);
    }
    const fits = align(maps);
    const disparity = stitch(maps, fits);
    const bytes = Uint8Array.from(disparity, (v) => Math.round((v / MAX_DISPARITY) * 255));
    await sharp(Buffer.from(bytes), { raw: { width: OUT_W, height: OUT_H, channels: 1 } }).png({ compressionLevel: 9 }).toFile(path.join(depthDir, `${id}.png`));

    if (preview) {
      const W = 1024, H = 512;
      const photo = await sharp(src, { raw: { width: SRC_W, height: SRC_H, channels: 3 } }).resize(W, H).raw().toBuffer();
      const map = Buffer.alloc(W * H * 3);
      // Shown on a log scale of distance, 0.75 m to 200 m, so the whole street reads.
      for (let i = 0; i < W * H; i++) {
        const metres = 1 / Math.max(disparity[i], 1 / 200);
        colour(1 - Math.log(metres / 0.75) / Math.log(200 / 0.75)).forEach((c, k) => (map[i * 3 + k] = c));
      }
      await sharp(Buffer.concat([photo, map]), { raw: { width: W, height: 2 * H, channels: 3 } }).jpeg({ quality: 82 }).toFile(path.join(previewDir, `${id}.jpg`));
    }
    const seconds = (Date.now() - started) / 1000 / (index + 1);
    console.log(`  ${index + 1}/${todo.length} ${id}  ground fit ${(100 * align.groundError).toFixed(0)}% median error  (${seconds.toFixed(1)} s each)`);
  }
}

if (process.argv[1] === fileURLToPath(import.meta.url)) await main();
