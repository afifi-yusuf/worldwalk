// Builds the graph of seams the viewer plans journeys on.
//
// A seam between panoramas A and B is defined by two headings: it sits at
// heading `exit` in A and at heading `entry` in B, and B is rotated so the two
// line up. Because B can be rotated freely and the seam can sit anywhere, each
// pair offers HEADINGS x HEADINGS candidate seams.
//
// A candidate is scored on two things, lower being better:
//   - pixels: how much the two panoramas differ inside the strip the blend
//     will cover (STRIP_CELLS wide, centred on the seam), comparing brightness
//     structure, colour and edges cell by cell;
//   - content: how unlike the two sides are to a pretrained model
//     (scripts/embed.mjs), so a street joins a street and not a wall that
//     happens to have the same colours. Two models are available: CLIP, which
//     compares the views centred on the seam, and DINOv2, which compares the
//     patch features inside the seam's strip.
//
// The whole search is run once per MODE (pixels only, CLIP, DINOv2, both), and
// the viewer can switch between the resulting sets of seams. The same
// panoramas are used in every mode, so the modes can be compared like for like.
//
// Each search runs in two stages on all CPU cores: every candidate is first
// scored on a short random projection of its pixel descriptor plus the content
// term, then the few best candidates per pair are re-scored exactly.
//
// Which panoramas take part:
//   - only ones with a position, in a city with at least MIN_CITY_PANOS left;
//   - not partly black, dark, blurred or featureless (pixel checks);
//   - selection can use the legacy appeal ranking, a neutral deterministic
//     cap, or technical-quality filtering followed by GPS + DINO diversity
//     with a small scenic quota.
//
// In each mode every panorama keeps its best seam to each other city. Seams inside a city
// are not kept: every seam in a journey should take you somewhere new.
//
// Output: public/graph.json, read by the viewer (src/journey.js plans on it).

import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { Worker, isMainThread, parentPort, workerData } from 'node:worker_threads';
import { workspaceRoot } from './workspace.mjs';

const WIDTH = 720; // analysis resolution: 0.5 degrees per pixel
const HEIGHT = 360;
const CELL = 8; // pixels, so each cell is 4 x 4 degrees
const HEADINGS = WIDTH / CELL; // 90 candidate seam headings per panorama
const CELL_DEG = 360 / HEADINGS;
const LAT_TOP = 44; // rows used: from 44 degrees up to 20 degrees down,
const LAT_BOTTOM = -20; // which leaves out the capture vehicle and the zenith
const ROWS = (LAT_TOP - LAT_BOTTOM) / CELL_DEG;
const ROW0 = ((90 - LAT_TOP) / 180) * HEIGHT;
const STRIP_CELLS = 6; // 24 degrees, roughly the blend width
const CHANNELS = 4; // brightness structure, two colour axes, edge strength
const WEIGHTS = [1.0, 0.7, 0.7, 1.5];
const MEAN_WEIGHT = 0.5; // overall brightness matters less: the blend evens it out
const DIM = STRIP_CELLS * ROWS * CHANNELS + 1;
const PROJECTED = 64; // length of the short descriptor used by the first stage
const SHORTLIST = 16; // candidates per pair re-scored exactly
const CLIP_VIEWS = 12; // must match scripts/embed.mjs
const CLIP_DIM = 512;
const CLIP_WEIGHT = 0.15; // cost added per unit of (1 - similarity) between the two views at the seam
const DINO_SLOTS = 45; // must match scripts/embed.mjs
const DINO_DIM = 384;
const DINO_SCALE = (127 * 8) ** 2; // the descriptors are unit vectors stored as bytes
// What each mode adds to the pixel term: [share of CLIP, share of DINOv2].
const ALL_MODES = { pixels: [0, 0], clip: [1, 0], dino: [0, 1], both: [0.5, 0.5] };
const requestedModes = (process.env.GRAPH_MODES ?? Object.keys(ALL_MODES).join(',')).split(',').map((name) => name.trim()).filter(Boolean);
for (const name of requestedModes) if (!ALL_MODES[name]) throw new Error(`Unknown graph mode "${name}".`);
const MODES = Object.fromEntries(requestedModes.map((name) => [name, ALL_MODES[name]]));
const TYPICAL_RMS = 0.06; // used to put the content term on the first stage's scale
const MIN_APPEAL = Number(process.env.MIN_APPEAL ?? 0.5); // CLIP appeal below this is left out
const MAX_PER_CITY = Number(process.env.MAX_PER_CITY ?? 70);
// This branch defaults to the selection that produced the best qualitative
// seams in our experiments. Set SELECTION_MODE=appeal or ordinary to reproduce
// the two earlier baselines.
const SELECTION_MODE = process.env.SELECTION_MODE ?? 'diverse';
if (!['appeal', 'ordinary', 'diverse'].includes(SELECTION_MODE)) throw new Error('SELECTION_MODE must be "appeal", "ordinary" or "diverse".');
const MIN_QUALITY = Number(process.env.MIN_QUALITY ?? 0.35);
const MIN_USABLE_VIEWS = Number(process.env.MIN_USABLE_VIEWS ?? 3);
const SCENIC_PER_CITY = Number(process.env.SCENIC_PER_CITY ?? 10);
const GRAPH_FILE = process.env.GRAPH_FILE ?? 'graph.json';
if (!/^graph(?:-[a-zA-Z0-9_-]+)?\.json$/.test(GRAPH_FILE)) throw new Error('GRAPH_FILE must look like graph-name.json.');
const MIN_CITY_PANOS = 4;
// Panoramas that cannot give a believable seam are left out.
const MAX_BLACK = 0.05; // share of the band that is black: half-sphere cameras, masks
const MIN_BRIGHTNESS = 0.3; // mean brightness of the band: night shots, tunnels
const MIN_SHARPNESS = 0.1; // spread of the Laplacian at 2048 px: blur, haze, pictures of nothing
const MIN_STRIP_CONTRAST = 0.06; // a seam needs something to line up, not a blank wall
const BLACK = 0.03; // a cell darker than this counts as black

// ---- worker: best seam for each pair ---------------------------------------

if (!isMainThread) {
  const { n } = workerData;
  const full = new Float32Array(workerData.full);
  const fullNorms = new Float32Array(workerData.fullNorms);
  const short = new Float32Array(workerData.short);
  const shortNorms = new Float32Array(workerData.shortNorms);
  const clip = workerData.clipWeight ? new Float32Array(workerData.clip) : null;
  const dino = workerData.dinoWeight ? new Int8Array(workerData.dino) : null;
  const { clipWeight, dinoWeight } = workerData;
  const city = new Int32Array(workerData.city);
  const next = new Int32Array(workerData.next);
  const outCost = new Float32Array(workerData.outCost);
  const outA = new Uint8Array(workerData.outA);
  const outB = new Uint8Array(workerData.outB);

  // CLIP view and DINOv2 slot nearest each seam heading.
  const viewOf = Uint8Array.from({ length: HEADINGS }, (_, h) => Math.round((h * CELL_DEG) / (360 / CLIP_VIEWS)) % CLIP_VIEWS);
  const slotOf = Uint8Array.from({ length: HEADINGS }, (_, h) => Math.round((h * CELL_DEG) / (360 / DINO_SLOTS)) % DINO_SLOTS);
  const unlikeClip = new Float32Array(CLIP_VIEWS * CLIP_VIEWS); // 1 - similarity, per pair of views
  const unlikeDino = new Float32Array(DINO_SLOTS * DINO_SLOTS); // the same, per pair of strips
  const content = new Float32Array(HEADINGS * HEADINGS); // weighted content cost of every candidate seam
  const shortScale = 2 * DIM * TYPICAL_RMS; // puts the content cost on the first stage's scale

  function exact(a, ha, b, hb) {
    const oa = (a * HEADINGS + ha) * DIM;
    const ob = (b * HEADINGS + hb) * DIM;
    let dot = 0;
    for (let d = 0; d < DIM; d++) dot += full[oa + d] * full[ob + d];
    return fullNorms[a * HEADINGS + ha] + fullNorms[b * HEADINGS + hb] - 2 * dot;
  }

  const listCost = new Float64Array(SHORTLIST);
  const listA = new Int32Array(SHORTLIST);
  const listB = new Int32Array(SHORTLIST);

  for (let a = Atomics.add(next, 0, 1); a < n; a = Atomics.add(next, 0, 1)) {
    for (let b = a + 1; b < n; b++) {
      if (city[a] === city[b]) continue; // stays Infinity
      if (clip) {
        for (let va = 0; va < CLIP_VIEWS; va++) {
          const oa = (a * CLIP_VIEWS + va) * CLIP_DIM;
          for (let vb = 0; vb < CLIP_VIEWS; vb++) {
            const ob = (b * CLIP_VIEWS + vb) * CLIP_DIM;
            let dot = 0;
            for (let d = 0; d < CLIP_DIM; d++) dot += clip[oa + d] * clip[ob + d];
            unlikeClip[va * CLIP_VIEWS + vb] = 1 - dot;
          }
        }
      }
      if (dino) {
        for (let sa = 0; sa < DINO_SLOTS; sa++) {
          const oa = (a * DINO_SLOTS + sa) * DINO_DIM;
          for (let sb = 0; sb < DINO_SLOTS; sb++) {
            const ob = (b * DINO_SLOTS + sb) * DINO_DIM;
            let dot = 0;
            for (let d = 0; d < DINO_DIM; d++) dot += dino[oa + d] * dino[ob + d];
            unlikeDino[sa * DINO_SLOTS + sb] = 1 - dot / DINO_SCALE;
          }
        }
      }
      if (clip || dino) {
        for (let ha = 0; ha < HEADINGS; ha++) {
          for (let hb = 0; hb < HEADINGS; hb++) {
            content[ha * HEADINGS + hb] =
              clipWeight * unlikeClip[viewOf[ha] * CLIP_VIEWS + viewOf[hb]] + dinoWeight * unlikeDino[slotOf[ha] * DINO_SLOTS + slotOf[hb]];
          }
        }
      }
      listCost.fill(Infinity);
      for (let ha = 0; ha < HEADINGS; ha++) {
        const oa = (a * HEADINGS + ha) * PROJECTED;
        const na = shortNorms[a * HEADINGS + ha];
        if (na === Infinity) continue;
        const row = ha * HEADINGS;
        for (let hb = 0; hb < HEADINGS; hb++) {
          const ob = (b * HEADINGS + hb) * PROJECTED;
          let dot = 0;
          for (let d = 0; d < PROJECTED; d++) dot += short[oa + d] * short[ob + d];
          const cost = na + shortNorms[b * HEADINGS + hb] - 2 * dot + shortScale * content[row + hb];
          if (cost < listCost[SHORTLIST - 1]) {
            let i = SHORTLIST - 1;
            for (; i > 0 && listCost[i - 1] > cost; i--) {
              listCost[i] = listCost[i - 1];
              listA[i] = listA[i - 1];
              listB[i] = listB[i - 1];
            }
            listCost[i] = cost;
            listA[i] = ha;
            listB[i] = hb;
          }
        }
      }
      let bestCost = Infinity, bestA = 0, bestB = 0;
      for (let i = 0; i < SHORTLIST && listCost[i] < Infinity; i++) {
        const rms = Math.sqrt(Math.max(exact(a, listA[i], b, listB[i]), 0) / DIM);
        const cost = rms + content[listA[i] * HEADINGS + listB[i]];
        if (cost < bestCost) [bestCost, bestA, bestB] = [cost, listA[i], listB[i]];
      }
      outCost[a * n + b] = outCost[b * n + a] = bestCost;
      outA[a * n + b] = outB[b * n + a] = bestA; // heading in the row's panorama
      outB[a * n + b] = outA[b * n + a] = bestB; // heading in the column's panorama
    }
    parentPort.postMessage(a);
  }
  process.exit(0);
}

// ---- main ------------------------------------------------------------------

const { default: sharp } = await import('sharp');
const { TIME_ZONES } = await import('./landmarks.mjs');

const root = workspaceRoot;
const panosFile = path.join(root, 'public', 'panos.json');
if (!fs.existsSync(panosFile)) {
  console.error('public/panos.json is missing. Run "npm run prepare-data" first.');
  process.exit(1);
}
const everyPano = JSON.parse(fs.readFileSync(panosFile, 'utf8'));
const threads = Math.max(1, Math.min(os.availableParallelism() - 1, 12));

// Mean of each channel in every 4 x 4 degree cell of the band of rows used.
async function cellFeatures(id) {
  const { data } = await sharp(path.join(root, 'public', 'panos', `${id}.jpg`))
    .resize(WIDTH, HEIGHT, { fit: 'fill' })
    .removeAlpha()
    .raw()
    .toBuffer({ resolveWithObject: true });

  const luma = new Float32Array(WIDTH * HEIGHT);
  for (let i = 0; i < WIDTH * HEIGHT; i++) {
    luma[i] = (0.299 * data[i * 3] + 0.587 * data[i * 3 + 1] + 0.114 * data[i * 3 + 2]) / 255;
  }
  const cells = new Float32Array(HEADINGS * ROWS * CHANNELS);
  for (let col = 0; col < HEADINGS; col++) {
    for (let row = 0; row < ROWS; row++) {
      let y = 0, c1 = 0, c2 = 0, edge = 0;
      for (let dy = 0; dy < CELL; dy++) {
        const py = ROW0 + row * CELL + dy;
        for (let dx = 0; dx < CELL; dx++) {
          const px = col * CELL + dx;
          const i = py * WIDTH + px;
          const r = data[i * 3] / 255, g = data[i * 3 + 1] / 255, b = data[i * 3 + 2] / 255;
          y += luma[i];
          c1 += r - g;
          c2 += b - (r + g) / 2;
          const right = luma[py * WIDTH + ((px + 1) % WIDTH)];
          const below = luma[(py + 1) * WIDTH + px];
          edge += Math.abs(right - luma[i]) + Math.abs(below - luma[i]);
        }
      }
      const count = CELL * CELL;
      const o = (col * ROWS + row) * CHANNELS;
      cells[o] = y / count;
      cells[o + 1] = c1 / count;
      cells[o + 2] = c2 / count;
      cells[o + 3] = edge / count;
    }
  }
  return cells;
}

// Share of black cells and mean brightness over the band of rows used.
function bandQuality(cells) {
  let black = 0, sum = 0;
  const count = HEADINGS * ROWS;
  for (let i = 0; i < count; i++) {
    sum += cells[i * CHANNELS];
    if (cells[i * CHANNELS] < BLACK) black++;
  }
  return { black: black / count, brightness: sum / count };
}

// Descriptor of the strip centred on the seam at heading index h (the seam is
// the left edge of column h).
function stripDescriptor(cells, h, out, offset) {
  let mean = 0;
  const half = STRIP_CELLS / 2;
  for (let s = 0; s < STRIP_CELLS; s++) {
    const col = (h - half + s + HEADINGS) % HEADINGS;
    for (let row = 0; row < ROWS; row++) mean += cells[(col * ROWS + row) * CHANNELS];
  }
  const count = STRIP_CELLS * ROWS;
  mean /= count;
  let k = offset;
  for (let s = 0; s < STRIP_CELLS; s++) {
    const col = (h - half + s + HEADINGS) % HEADINGS;
    for (let row = 0; row < ROWS; row++) {
      const o = (col * ROWS + row) * CHANNELS;
      out[k++] = (cells[o] - mean) * WEIGHTS[0];
      out[k++] = cells[o + 1] * WEIGHTS[1];
      out[k++] = cells[o + 2] * WEIGHTS[2];
      out[k++] = cells[o + 3] * WEIGHTS[3];
    }
  }
  out[k] = mean * MEAN_WEIGHT * Math.sqrt(count);
}

// How much fine detail the panorama holds: the standard deviation of the
// Laplacian over the band of rows used, at 2048 pixels wide. Blurred, hazy and
// featureless pictures score low.
async function sharpness(id) {
  const width = 2048, height = 1024;
  const { data } = await sharp(path.join(root, 'public', 'panos', `${id}.jpg`))
    .resize(width, height, { fit: 'fill' })
    .greyscale()
    .raw()
    .toBuffer({ resolveWithObject: true });
  const top = Math.round((height * (90 - LAT_TOP)) / 180);
  const bottom = Math.round((height * (90 - LAT_BOTTOM)) / 180);
  let count = 0, sum = 0, squares = 0;
  for (let y = top; y < bottom; y++) {
    for (let x = 1; x < width - 1; x++) {
      const i = y * width + x;
      const laplacian = (data[i - 1] + data[i + 1] + data[i - width] + data[i + width] - 4 * data[i]) / 255;
      sum += laplacian;
      squares += laplacian * laplacian;
      count++;
    }
  }
  return Math.sqrt(squares / count - (sum / count) ** 2);
}

// A seam is not allowed where much of its strip is black, or where the strip
// is so uniform that there is nothing for the two sides to agree on.
function stripUsable(cells, h) {
  let black = 0, sum = 0, squares = 0;
  const half = STRIP_CELLS / 2;
  for (let s = 0; s < STRIP_CELLS; s++) {
    const col = (h - half + s + HEADINGS) % HEADINGS;
    for (let row = 0; row < ROWS; row++) {
      const y = cells[(col * ROWS + row) * CHANNELS];
      if (y < BLACK) black++;
      sum += y;
      squares += y * y;
    }
  }
  const count = STRIP_CELLS * ROWS;
  const contrast = Math.sqrt(Math.max(squares / count - (sum / count) ** 2, 0));
  return black <= 0.1 * count && contrast >= MIN_STRIP_CONTRAST;
}

let clock = Date.now();
const lap = () => `${((Date.now() - clock) / 1000).toFixed(1)} s` + ((clock = Date.now()), '');

console.log(`Reading ${everyPano.length} panoramas…`);
const everyCells = new Array(everyPano.length);
let read = 0;
await Promise.all(
  Array.from({ length: 8 }, async () => {
    for (let p = read++; p < everyPano.length; p = read++) everyCells[p] = await cellFeatures(everyPano[p].id);
  })
);
const clipDir = path.join(root, 'data', 'clip');
const haveClip = fs.existsSync(path.join(clipDir, 'scores.json'));
const scores = haveClip ? JSON.parse(fs.readFileSync(path.join(clipDir, 'scores.json'), 'utf8')) : {};
if (!haveClip) console.log('  No CLIP data (run "npm run embed"): choosing and matching on pixels only.');
if (SELECTION_MODE === 'diverse' && !everyPano.every((pano) => Number.isFinite(scores[pano.id]?.quality))) {
  console.error('Diverse selection needs the new quality/scenic scores. Run "npm run embed" once, then rebuild the graph.');
  process.exit(1);
}

// Load cached DINO seam descriptors early so diverse selection can use their
// average as a compact panorama-level visual descriptor. The same bytes are
// reused later for seam matching; no model runs here.
const dinoDir = path.join(root, 'data', 'dino');
let dinoAt = null, dinoAll = null;
if (fs.existsSync(path.join(dinoDir, 'ids.json')) && fs.existsSync(path.join(dinoDir, 'seams.i8'))) {
  const ids = JSON.parse(fs.readFileSync(path.join(dinoDir, 'ids.json'), 'utf8'));
  dinoAt = new Map(ids.map((id, i) => [id, i]));
  const bytes = fs.readFileSync(path.join(dinoDir, 'seams.i8'));
  dinoAll = new Int8Array(bytes.buffer, bytes.byteOffset, bytes.byteLength);
}

const dropped = { 'without a position': 0, 'partly black': 0, dark: 0, 'blurred or featureless': 0, 'low CLIP quality': 0, 'unappealing': 0, 'over the limit for their city': 0, 'in a city with too few left': 0 };
const isPlaced = (pano) => !pano.placeholder && Number.isFinite(pano.lat) && Number.isFinite(pano.lon) && pano.place;
const keep = everyPano.map((pano, p) => {
  if (!isPlaced(pano)) return dropped['without a position']++, false;
  const { black, brightness } = bandQuality(everyCells[p]);
  if (black > MAX_BLACK) return dropped['partly black']++, false;
  if (brightness < MIN_BRIGHTNESS) return dropped.dark++, false;
  if (SELECTION_MODE === 'appeal' && haveClip && !(scores[pano.id]?.appeal >= MIN_APPEAL)) return dropped.unappealing++, false;
  if (SELECTION_MODE === 'diverse' && (scores[pano.id].quality < MIN_QUALITY || scores[pano.id].usableViews < MIN_USABLE_VIEWS)) return dropped['low CLIP quality']++, false;
  return true;
});
// Sharpness needs a larger copy of the image, so it is only measured for the
// panoramas that passed the cheaper checks.
let measured = 0;
await Promise.all(
  Array.from({ length: 8 }, async () => {
    for (let p = measured++; p < everyPano.length; p = measured++) {
      if (keep[p] && (await sharpness(everyPano[p].id)) < MIN_SHARPNESS) {
        keep[p] = false;
        dropped['blurred or featureless']++;
      }
    }
  })
);
// Appeal mode keeps the most appealing city members. Ordinary mode applies the
// same cap deterministically. Diverse mode reserves a small, spatially varied
// scenic set and fills the rest by combined GPS and DINO visual diversity.
const appeal = (pano) => scores[pano.id]?.appeal ?? 0.5;
const quality = (pano) => scores[pano.id]?.quality ?? 0.5;
const scenic = (pano) => scores[pano.id]?.scenic ?? appeal(pano);
const RAD = Math.PI / 180;
const geoKm = (a, b) => {
  const dLat = (a.lat - b.lat) * RAD, dLon = (a.lon - b.lon) * RAD;
  const h = Math.sin(dLat / 2) ** 2 + Math.cos(a.lat * RAD) * Math.cos(b.lat * RAD) * Math.sin(dLon / 2) ** 2;
  return 2 * 6371 * Math.asin(Math.sqrt(h));
};
const dinoVectors = new Map();
function dinoVector(p) {
  if (dinoVectors.has(p)) return dinoVectors.get(p);
  const at = dinoAt?.get(everyPano[p].id);
  if (at === undefined || !dinoAll) return null;
  const vector = new Float32Array(DINO_DIM);
  const from = at * DINO_SLOTS * DINO_DIM;
  for (let slot = 0; slot < DINO_SLOTS; slot++) for (let d = 0; d < DINO_DIM; d++) vector[d] += dinoAll[from + slot * DINO_DIM + d];
  let norm = 0;
  for (const value of vector) norm += value * value;
  norm = Math.sqrt(norm) || 1;
  for (let d = 0; d < DINO_DIM; d++) vector[d] /= norm;
  dinoVectors.set(p, vector);
  return vector;
}
function diversity(a, b) {
  const geo = Math.min(geoKm(everyPano[a], everyPano[b]) / 2, 1); // saturates at two kilometres
  const x = dinoVector(a), y = dinoVector(b);
  if (!x || !y) return geo;
  let dot = 0;
  for (let d = 0; d < DINO_DIM; d++) dot += x[d] * y[d];
  const visual = Math.min(Math.max((1 - dot) / 0.35, 0), 1);
  return 0.5 * geo + 0.5 * visual;
}
function fillDiverse(pool, selected, target, scenicWeight = 0) {
  const chosen = new Set(selected);
  while (selected.length < target) {
    let best = -1, bestScore = -Infinity;
    for (const p of pool) {
      if (chosen.has(p)) continue;
      const novelty = selected.length ? Math.min(...selected.map((q) => diversity(p, q))) : quality(everyPano[p]);
      const score = (1 - scenicWeight) * novelty + scenicWeight * scenic(everyPano[p]);
      if (score > bestScore || (score === bestScore && everyPano[p].id < everyPano[best]?.id)) (best = p), (bestScore = score);
    }
    if (best === -1) break;
    selected.push(best);
    chosen.add(best);
  }
  return selected;
}
{
  const byCity = new Map();
  everyPano.forEach((pano, p) => keep[p] && (byCity.get(pano.place) ?? byCity.set(pano.place, []).get(pano.place)).push(p));
  for (const original of byCity.values()) {
    let members = [...original];
    if (members.length > MAX_PER_CITY && SELECTION_MODE === 'diverse') {
      const scenicTarget = Math.min(SCENIC_PER_CITY, MAX_PER_CITY);
      const scenicPool = [...members].sort((x, y) => scenic(everyPano[y]) - scenic(everyPano[x])).slice(0, Math.max(scenicTarget * 4, scenicTarget));
      const selected = [];
      fillDiverse(scenicPool, selected, scenicTarget, 0.35);
      fillDiverse(members, selected, MAX_PER_CITY);
      const chosen = new Set(selected);
      members = selected;
      for (const p of original) if (!chosen.has(p)) (keep[p] = false), dropped['over the limit for their city']++;
    } else {
      if (SELECTION_MODE === 'appeal') members.sort((x, y) => appeal(everyPano[y]) - appeal(everyPano[x]));
      else members.sort((x, y) => everyPano[x].id.localeCompare(everyPano[y].id));
      for (const p of members.splice(MAX_PER_CITY)) (keep[p] = false), dropped['over the limit for their city']++;
    }
    if (members.length < MIN_CITY_PANOS) for (const p of members) (keep[p] = false), dropped['in a city with too few left']++;
  }
}
const panos = everyPano.filter((_, p) => keep[p]);
const panoCells = everyCells.filter((_, p) => keep[p]);
const n = panos.length;
console.log(
  `  done in ${lap()}. Using ${n}; left out ` +
    Object.entries(dropped).filter(([, count]) => count).map(([why, count]) => `${count} ${why}`).join(', ') + '.'
);

const shared = (Type, length) => new Type(new SharedArrayBuffer(length * Type.BYTES_PER_ELEMENT));
const full = shared(Float32Array, n * HEADINGS * DIM);
const fullNorms = shared(Float32Array, n * HEADINGS);
const short = shared(Float32Array, n * HEADINGS * PROJECTED);
const shortNorms = shared(Float32Array, n * HEADINGS);

// Fixed random projection (same numbers every run) for the first stage.
let seed = 12345;
const random = () => ((seed = (seed * 1664525 + 1013904223) >>> 0) + 0.5) / 4294967296;
const gaussian = () => Math.sqrt(-2 * Math.log(random())) * Math.cos(2 * Math.PI * random());
const projection = Float32Array.from({ length: DIM * PROJECTED }, () => gaussian() / Math.sqrt(PROJECTED));

console.log(`Describing ${n} panoramas (${HEADINGS} headings each)…`);
{
  {
    for (let p = 0; p < n; p++) {
      const cells = panoCells[p];
      for (let h = 0; h < HEADINGS; h++) {
        const index = p * HEADINGS + h;
        stripDescriptor(cells, h, full, index * DIM);
        let sum = 0;
        for (let d = 0; d < DIM; d++) sum += full[index * DIM + d] ** 2;
        fullNorms[index] = sum;
        let shortSum = 0;
        for (let j = 0; j < PROJECTED; j++) {
          let value = 0;
          for (let d = 0; d < DIM; d++) value += full[index * DIM + d] * projection[d * PROJECTED + j];
          short[index * PROJECTED + j] = value;
          shortSum += value * value;
        }
        shortNorms[index] = shortSum;
        // An infinite norm makes every seam at this heading cost infinity.
        if (!stripUsable(cells, h)) fullNorms[index] = shortNorms[index] = Infinity;
      }
    }
  }
}
console.log(`  done in ${lap()}`);

const cityNames = [...new Set(panos.map((p) => p.place))];
const city = shared(Int32Array, n);
panos.forEach((pano, i) => (city[i] = cityNames.indexOf(pano.place)));

let clip = null;
if (haveClip) {
  const ids = JSON.parse(fs.readFileSync(path.join(clipDir, 'ids.json'), 'utf8'));
  const at = new Map(ids.map((id, i) => [id, i]));
  const bytes = fs.readFileSync(path.join(clipDir, 'views.f32'));
  const all = new Float32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4);
  const stride = CLIP_VIEWS * CLIP_DIM;
  clip = shared(Float32Array, n * stride);
  panos.forEach((pano, i) => clip.set(all.subarray(at.get(pano.id) * stride, (at.get(pano.id) + 1) * stride), i * stride));
}

let dino = null;
if (dinoAt && dinoAll) {
  if (panos.every((pano) => dinoAt.has(pano.id))) {
    const stride = DINO_SLOTS * DINO_DIM;
    dino = shared(Int8Array, n * stride);
    panos.forEach((pano, i) => dino.set(dinoAll.subarray(dinoAt.get(pano.id) * stride, (dinoAt.get(pano.id) + 1) * stride), i * stride));
  } else {
    console.log('  DINOv2 data does not cover every panorama (run "npm run embed"): leaving its modes out.');
  }
}

// DINOv2 strip similarities spread differently from CLIP view similarities.
// Its weight is set so that, over random pairs, both terms vary by the same
// amount; otherwise "both" would really mean "mostly one of them".
let dinoWeight = CLIP_WEIGHT;
if (clip && dino) {
  let seed = 4242;
  const rand = (m) => ((seed = (seed * 1664525 + 1013904223) >>> 0) % m);
  const spread = (values) => {
    const mean = values.reduce((x, y) => x + y, 0) / values.length;
    return Math.sqrt(values.reduce((x, y) => x + (y - mean) ** 2, 0) / values.length);
  };
  const c = [], d = [];
  for (let k = 0; k < 4000; k++) {
    const a = rand(n), b = rand(n);
    if (a === b) continue;
    const ca = (a * CLIP_VIEWS + rand(CLIP_VIEWS)) * CLIP_DIM, cb = (b * CLIP_VIEWS + rand(CLIP_VIEWS)) * CLIP_DIM;
    let dot = 0;
    for (let i = 0; i < CLIP_DIM; i++) dot += clip[ca + i] * clip[cb + i];
    c.push(1 - dot);
    const da = (a * DINO_SLOTS + rand(DINO_SLOTS)) * DINO_DIM, db = (b * DINO_SLOTS + rand(DINO_SLOTS)) * DINO_DIM;
    dot = 0;
    for (let i = 0; i < DINO_DIM; i++) dot += dino[da + i] * dino[db + i];
    d.push(1 - dot / DINO_SCALE);
  }
  dinoWeight = Number(((CLIP_WEIGHT * spread(c)) / spread(d)).toFixed(4));
  console.log(`Content weights: CLIP ${CLIP_WEIGHT}, DINOv2 ${dinoWeight} (spread of 1 - similarity over random pairs: ${spread(c).toFixed(3)} and ${spread(d).toFixed(3)})`);
}

const outCost = shared(Float32Array, n * n);
const outA = shared(Uint8Array, n * n);
const outB = shared(Uint8Array, n * n);
const next = shared(Int32Array, 1);
const headingDeg = (h) => h * CELL_DEG - 180; // 0 is the centre of the image

async function search(clipShare, dinoShare) {
  outCost.fill(Infinity);
  next[0] = 0;
  let rows = 0;
  await Promise.all(
    Array.from({ length: threads }, () =>
      new Promise((resolve, reject) => {
        const worker = new Worker(fileURLToPath(import.meta.url), {
          workerData: {
            n,
            full: full.buffer, fullNorms: fullNorms.buffer, short: short.buffer, shortNorms: shortNorms.buffer,
            clip: clip?.buffer, dino: dino?.buffer, clipWeight: clipShare * CLIP_WEIGHT, dinoWeight: dinoShare * dinoWeight,
            city: city.buffer, next: next.buffer, outCost: outCost.buffer, outA: outA.buffer, outB: outB.buffer,
          },
        });
        worker.on('message', () => ++rows % 50 === 0 && process.stdout.write(`\r${rows}/${n}`));
        worker.on('error', reject);
        worker.on('exit', resolve);
      })
    )
  );
  // Each panorama's best seam to every other city.
  const edgeStart = [0];
  const edgeTo = [], edgeExit = [], edgeEntry = [], edgeCost = [];
  for (let a = 0; a < n; a++) {
    const best = new Int32Array(cityNames.length).fill(-1);
    for (let b = 0; b < n; b++) {
      const c = outCost[a * n + b];
      if (c === Infinity) continue;
      if (best[city[b]] === -1 || c < outCost[a * n + best[city[b]]]) best[city[b]] = b;
    }
    for (const b of best) {
      if (b === -1) continue;
      edgeTo.push(b);
      edgeExit.push(headingDeg(outA[a * n + b]));
      edgeEntry.push(headingDeg(outB[a * n + b]));
      edgeCost.push(Math.round(outCost[a * n + b] * 10000));
    }
    edgeStart.push(edgeTo.length);
  }
  return { edgeStart, edgeTo, edgeExit, edgeEntry, edgeCost };
}

console.log(`${(n * (n - 1)) / 2} pairs x ${HEADINGS * HEADINGS} seams on ${threads} threads, ${cityNames.length} cities.`);
const modes = {};
for (const [name, [clipShare, dinoShare]] of Object.entries(MODES)) {
  if ((clipShare && !clip) || (dinoShare && !dino)) continue;
  modes[name] = await search(clipShare, dinoShare);
  const sorted = [...modes[name].edgeCost].sort((x, y) => x - y).map((c) => c / 10000);
  console.log(`\r  ${name.padEnd(7)} ${modes[name].edgeTo.length} seams in ${lap()}; cost best ${sorted[0]}, median ${sorted[sorted.length >> 1]}, worst ${sorted[sorted.length - 1]}`);
}
// How often two modes choose the same seam for the same pair of panoramas.
const names = Object.keys(modes);
for (let i = 0; i < names.length; i++) {
  for (let j = i + 1; j < names.length; j++) {
    const x = modes[names[i]], y = modes[names[j]];
    const seen = new Set();
    for (let a = 0; a < n; a++) for (let e = x.edgeStart[a]; e < x.edgeStart[a + 1]; e++) seen.add(`${a}>${x.edgeTo[e]}@${x.edgeExit[e]},${x.edgeEntry[e]}`);
    let same = 0;
    for (let a = 0; a < n; a++) for (let e = y.edgeStart[a]; e < y.edgeStart[a + 1]; e++) if (seen.has(`${a}>${y.edgeTo[e]}@${y.edgeExit[e]},${y.edgeEntry[e]}`)) same++;
    console.log(`  ${names[i]} and ${names[j]} agree on ${((100 * same) / y.edgeTo.length).toFixed(0)}% of seams`);
  }
}

// ---- write -------------------------------------------------------------------

const cities = cityNames.map((name, c) => {
  const members = panos.map((_, i) => i).filter((i) => city[i] === c);
  const mean = (key) => members.reduce((sum, i) => sum + panos[i][key], 0) / members.length;
  // Appeal mode preserves its legacy landmark bonus. Diverse mode may use a
  // scenic panorama for the city card, but that choice does not affect routes.
  const rank = (i) => appeal(panos[i]) + (panos[i].landmark ? 0.2 : 0);
  const hero = SELECTION_MODE === 'appeal'
    ? members.reduce((x, y) => (rank(y) > rank(x) ? y : x))
    : SELECTION_MODE === 'diverse'
      ? members.reduce((x, y) => (scenic(panos[y]) > scenic(panos[x]) ? y : x))
      : members[0];
  return { name, lat: Number(mean('lat').toFixed(4)), lon: Number(mean('lon').toFixed(4)), tz: TIME_ZONES[name] ?? null, count: members.length, hero };
});

const nodes = panos.map((pano, i) => {
  const score = scores[pano.id];
  return {
    id: pano.id,
    city: city[i],
    lat: Number(pano.lat.toFixed(6)),
    lon: Number(pano.lon.toFixed(6)),
    heading: pano.heading,
    ...(pano.landmark ? { landmark: pano.landmark, landmarkBearing: pano.landmarkBearing, landmarkMetres: pano.landmarkMetres } : {}),
    credit: pano.credit,
    captured: pano.captured,
    quality: Number(quality(pano).toFixed(3)),
    scenic: Number(scenic(pano).toFixed(3)),
    // Backward compatibility for legacy appeal-mode graphs.
    appeal: Number(appeal(pano).toFixed(3)),
    // Journeys open toward the clearest direction, not the most touristy one.
    best: score ? (score.bestQuality ?? score.best) * (360 / CLIP_VIEWS) - 180 : 0,
    bestScenic: score ? (score.bestScenic ?? score.best) * (360 / CLIP_VIEWS) - 180 : 0,
  };
});

console.log(cities.map((c) => `${c.name} ${c.count}`).join(', '));

fs.writeFileSync(
  path.join(root, 'public', GRAPH_FILE),
  JSON.stringify({
    measure: 'seam-strip RMS difference + weighted (1 - model similarity); stored x 10000, lower is better',
    weights: { clip: CLIP_WEIGHT, dino: dinoWeight },
    stripDegrees: STRIP_CELLS * CELL_DEG,
    selectionMode: SELECTION_MODE,
    leftOut: dropped,
    cities,
    nodes,
    // One set of seams per way of scoring them; the viewer picks one.
    modes,
  })
);
console.log(`Wrote public/${GRAPH_FILE} (${n} panoramas, ${cities.length} cities; ${SELECTION_MODE} selection).`);
