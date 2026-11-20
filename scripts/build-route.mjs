// Finds, for every pair of panoramas, the pair of headings at which they agree
// best, then orders the panoramas into a loop that uses the best seams.
//
// A transition from panorama A to panorama B is defined by two headings: the
// seam sits at heading `exit` in A and at heading `entry` in B, and B is
// rotated so the two line up. Because B can be rotated freely and the seam can
// sit anywhere, each pair offers HEADINGS x HEADINGS candidate seams.
//
// A candidate is scored by how much the two panoramas differ inside the strip
// that the blend will cover (STRIP_CELLS wide, centred on the seam), comparing
// brightness structure, colour and edges cell by cell. Lower is better. This
// is a hand-built measure of seam agreement, not a learned similarity.
//
// To scale to a thousand or more panoramas the search runs in two stages on
// all CPU cores: every candidate is first scored on a short random projection
// of its descriptor, then the few best candidates per pair are re-scored
// exactly. `--exhaustive` scores every candidate exactly instead (slow; used
// to check that the fast search finds the same seams).
//
// Pairs of panoramas closer together than MIN_KM are not allowed to join, so
// the route cannot pass off neighbouring shots of one street as travel. When a
// panorama has no real position it may only join one that has; if no panorama
// has a real position, every pair is allowed.
//
// Panoramas that have no position (when others do), are badly tilted, partly
// black, dark, blurred or featureless are left out,
// and no seam is placed where a strip is largely black.
//
// Output: public/route.json, read by the viewer.

import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { Worker, isMainThread, parentPort, workerData } from 'node:worker_threads';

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
const MIN_KM = 0.5;
// Panoramas that cannot give a believable seam are left out of the route.
const MAX_TILT = 8; // degrees off level (from the source's camera rotation, when known)
const MAX_BLACK = 0.05; // share of the band that is black: half-sphere cameras, masks
const MIN_BRIGHTNESS = 0.3; // mean brightness of the band: night shots, tunnels
const MIN_SHARPNESS = 0.1; // spread of the Laplacian at 2048 px: blur, haze, pictures of nothing
const MIN_STRIP_CONTRAST = 0.06; // a seam needs something to line up, not a blank wall
const BLACK = 0.03; // a cell darker than this counts as black

// ---- worker: best seam for each pair ---------------------------------------

if (!isMainThread) {
  const { n, exhaustive, allowAll } = workerData;
  const full = new Float32Array(workerData.full);
  const fullNorms = new Float32Array(workerData.fullNorms);
  const short = exhaustive ? full : new Float32Array(workerData.short);
  const shortNorms = exhaustive ? fullNorms : new Float32Array(workerData.shortNorms);
  const size = exhaustive ? DIM : PROJECTED;
  const position = new Float64Array(workerData.position); // lat, lon per panorama, NaN if unknown
  const next = new Int32Array(workerData.next);
  const outCost = new Float32Array(workerData.outCost);
  const outA = new Uint8Array(workerData.outA);
  const outB = new Uint8Array(workerData.outB);

  const RAD = Math.PI / 180;
  function allowed(a, b) {
    if (allowAll) return true;
    const latA = position[a * 2], latB = position[b * 2];
    const knownA = !Number.isNaN(latA), knownB = !Number.isNaN(latB);
    if (!knownA || !knownB) return knownA || knownB;
    const dLat = (latB - latA) * RAD;
    const dLon = (position[b * 2 + 1] - position[a * 2 + 1]) * RAD;
    const h = Math.sin(dLat / 2) ** 2 + Math.cos(latA * RAD) * Math.cos(latB * RAD) * Math.sin(dLon / 2) ** 2;
    return 2 * 6371 * Math.asin(Math.sqrt(h)) >= MIN_KM;
  }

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
      if (!allowed(a, b)) continue; // stays Infinity
      listCost.fill(Infinity);
      for (let ha = 0; ha < HEADINGS; ha++) {
        const oa = (a * HEADINGS + ha) * size;
        const na = shortNorms[a * HEADINGS + ha];
        for (let hb = 0; hb < HEADINGS; hb++) {
          const ob = (b * HEADINGS + hb) * size;
          let dot = 0;
          for (let d = 0; d < size; d++) dot += short[oa + d] * short[ob + d];
          const cost = na + shortNorms[b * HEADINGS + hb] - 2 * dot;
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
      for (let i = 0; i < (exhaustive ? 1 : SHORTLIST); i++) {
        const cost = exhaustive ? listCost[i] : exact(a, listA[i], b, listB[i]);
        if (cost < bestCost) [bestCost, bestA, bestB] = [cost, listA[i], listB[i]];
      }
      const rms = Math.sqrt(Math.max(bestCost, 0) / DIM);
      outCost[a * n + b] = outCost[b * n + a] = rms;
      outA[a * n + b] = outB[b * n + a] = bestA; // heading in the row's panorama
      outB[a * n + b] = outA[b * n + a] = bestB; // heading in the column's panorama
    }
    parentPort.postMessage(a);
  }
  process.exit(0);
}

// ---- main ------------------------------------------------------------------

const { default: sharp } = await import('sharp');
const { placeholderPosition } = await import('./placeholders.mjs');

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const panosFile = path.join(root, 'public', 'panos.json');
if (!fs.existsSync(panosFile)) {
  console.error('public/panos.json is missing. Run "npm run prepare-data" first.');
  process.exit(1);
}
const everyPano = JSON.parse(fs.readFileSync(panosFile, 'utf8'));
const exhaustive = process.argv.includes('--exhaustive');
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
const dropped = { 'without a position': 0, tilted: 0, 'partly black': 0, dark: 0, 'blurred or featureless': 0 };
// Once some panoramas have real positions, ones without (the Metropolis
// subset, until its coordinates arrive) cannot be placed on the map or kept
// apart from their neighbours, so they stay out of the route.
const isPlaced = (pano) => !pano.placeholder && Number.isFinite(pano.lat) && Number.isFinite(pano.lon);
const somePlaced = everyPano.some(isPlaced);
const keep = everyPano.map((pano, p) => {
  if (somePlaced && !isPlaced(pano)) return dropped['without a position']++, false;
  const { black, brightness } = bandQuality(everyCells[p]);
  if (pano.tilt > MAX_TILT) return dropped.tilted++, false;
  if (black > MAX_BLACK) return dropped['partly black']++, false;
  if (brightness < MIN_BRIGHTNESS) return dropped.dark++, false;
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
const panos = everyPano.filter((_, p) => keep[p]);
const panoCells = everyCells.filter((_, p) => keep[p]);
const n = panos.length;
console.log(
  `  done in ${lap()}. Using ${n}; left out ` +
    Object.entries(dropped).map(([why, count]) => `${count} ${why}`).join(', ') + '.'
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

const position = shared(Float64Array, n * 2).fill(NaN);
panos.forEach((pano, i) => {
  if (!pano.placeholder && Number.isFinite(pano.lat) && Number.isFinite(pano.lon)) position.set([pano.lat, pano.lon], i * 2);
});
const located = panos.filter((_, i) => !Number.isNaN(position[i * 2])).length;
const allowAll = located === 0;

const outCost = shared(Float32Array, n * n).fill(Infinity);
const outA = shared(Uint8Array, n * n);
const outB = shared(Uint8Array, n * n);
const next = shared(Int32Array, 1);

console.log(
  `Searching ${(n * (n - 1)) / 2} pairs x ${HEADINGS * HEADINGS} seams on ${threads} threads` +
    (exhaustive ? ' (exhaustive)' : '') +
    (allowAll ? '' : `; ${located} panoramas have positions, pairs under ${MIN_KM} km apart are excluded`) +
    '…'
);
let rows = 0;
await Promise.all(
  Array.from({ length: threads }, () =>
    new Promise((resolve, reject) => {
      const worker = new Worker(fileURLToPath(import.meta.url), {
        workerData: {
          n, exhaustive, allowAll,
          full: full.buffer, fullNorms: fullNorms.buffer, short: short.buffer, shortNorms: shortNorms.buffer,
          position: position.buffer, next: next.buffer, outCost: outCost.buffer, outA: outA.buffer, outB: outB.buffer,
        },
      });
      worker.on('message', () => process.stdout.write(`\r${++rows}/${n}`));
      worker.on('error', reject);
      worker.on('exit', resolve);
    })
  )
);
console.log(`\n  done in ${lap()}`);

// ---- order the panoramas into a loop ---------------------------------------

const cost = (a, b) => outCost[a * n + b];
const loopCost = (tour) => tour.reduce((sum, a, i) => sum + cost(a, tour[(i + 1) % n]), 0);

// Start from the single best seam and keep stepping to the closest unvisited
// panorama, then untangle the loop with 2-opt swaps.
let start = 0;
for (let i = 0; i < n * n; i++) if (outCost[i] < outCost[start]) start = i;
start = Math.floor(start / n);

const tour = [start];
const visited = new Uint8Array(n);
visited[start] = 1;
while (tour.length < n) {
  const here = tour[tour.length - 1];
  let nearest = -1;
  for (let c = 0; c < n; c++) if (!visited[c] && (nearest === -1 || cost(here, c) < cost(here, nearest))) nearest = c;
  tour.push(nearest);
  visited[nearest] = 1;
}
const greedyCost = loopCost(tour);

const deadline = Date.now() + 120_000;
for (let improved = true; improved && Date.now() < deadline; ) {
  improved = false;
  for (let i = 0; i < n - 1; i++) {
    for (let j = i + 2; j < n; j++) {
      if (i === 0 && j === n - 1) continue;
      const a = tour[i], b = tour[i + 1], c = tour[j], d = tour[(j + 1) % n];
      if (cost(a, c) + cost(b, d) < cost(a, b) + cost(c, d) - 1e-7) {
        for (let lo = i + 1, hi = j; lo < hi; lo++, hi--) [tour[lo], tour[hi]] = [tour[hi], tour[lo]];
        improved = true;
      }
    }
  }
}
console.log(`Ordered the loop in ${lap()}`);

// ---- report and write -------------------------------------------------------

const headingDeg = (h) => h * CELL_DEG - 180; // 0 is the centre of the image
const stops = tour.map((a, i) => {
  const b = tour[(i + 1) % n];
  return {
    id: panos[a].id,
    exit: headingDeg(outA[a * n + b]), // seam heading in this panorama
    entry: headingDeg(outB[a * n + b]), // the same seam's heading in the next panorama
    cost: Number(cost(a, b).toFixed(4)),
  };
});

const sorted = stops.map((s) => s.cost).sort((x, y) => x - y);
const unusable = sorted.filter((c) => !Number.isFinite(c)).length;
console.log(`Mean seam difference (lower is better):`);
console.log(`  matched route (greedy)       ${(greedyCost / n).toFixed(4)}`);
console.log(`  matched route (after 2-opt)  ${(loopCost(tour) / n).toFixed(4)}`);
console.log(`  best ${sorted[0]}, median ${sorted[n >> 1]}, worst ${sorted[n - 1]}`);
if (unusable) console.log(`  WARNING: ${unusable} seams join pairs that were not allowed to match.`);

fs.writeFileSync(
  path.join(root, 'public', 'route.json'),
  JSON.stringify({ measure: 'seam-strip RMS difference, lower is better', stripDegrees: STRIP_CELLS * CELL_DEG, leftOut: dropped, stops }, null, 1)
);

// Placeholder positions follow the route so the made-up cities change in
// blocks along the journey instead of at random.
if (allowAll && panos.some((p) => p.placeholder)) {
  tour.forEach((index, i) => Object.assign(panos[index], placeholderPosition(i, n)));
  fs.writeFileSync(panosFile, JSON.stringify(everyPano, null, 1));
}
console.log(`Wrote public/route.json (${n} stops).`);
