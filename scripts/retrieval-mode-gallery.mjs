// Generates a static comparison of the four seam-retrieval modes already in
// graph.json. It never runs CLIP or DINOv2: it only reads their graph results,
// renders seam-centred views, and applies the same offline blend to each mode.

import fs from 'node:fs';
import path from 'node:path';
import sharp from 'sharp';
import { profile, projectRoot, publicRoot } from './workspace.mjs';

const value = (name, fallback) => {
  const i = process.argv.indexOf(`--${name}`);
  return i === -1 ? fallback : process.argv[i + 1];
};
const queryCount = Number(value('queries', 30));
if (!Number.isInteger(queryCount) || queryCount < 1) throw new Error('--queries must be a positive integer.');
const outputRoot = path.resolve(value('output', path.join(projectRoot, 'out', `retrieval-modes-${profile || 'main'}`)));
const imageRoot = path.join(outputRoot, 'images');
fs.mkdirSync(imageRoot, { recursive: true });

const graphFile = path.join(publicRoot, 'graph.json');
if (!fs.existsSync(graphFile)) throw new Error(`${graphFile} is missing.`);
const graph = JSON.parse(fs.readFileSync(graphFile, 'utf8'));
const modeOrder = ['pixels', 'clip', 'dino', 'both'];
const modes = modeOrder.filter((name) => graph.modes?.[name]);
if (modes.length < 2) throw new Error(`The graph needs at least two retrieval modes; found ${modes.join(', ') || 'none'}.`);

const W = 480, H = 300;
const SOURCE_W = 1440, SOURCE_H = 720;
const FOV = 100;
const BLEND_SHARE = 0.15;
const PYRAMID_LEVELS = 5;

const clamp = (x, low, high) => Math.max(low, Math.min(high, x));
const smoothstep = (a, b, x) => {
  const t = clamp((x - a) / (b - a), 0, 1);
  return t * t * (3 - 2 * t);
};

async function loadPanorama(id) {
  const file = path.join(publicRoot, 'panos', `${id}.jpg`);
  if (!fs.existsSync(file)) throw new Error(`Missing panorama ${file}`);
  return sharp(file).resize(SOURCE_W, SOURCE_H, { fit: 'fill' }).removeAlpha().raw().toBuffer();
}

// Bilinear perspective projection from an equirectangular panorama. Heading is
// measured in degrees from the centre of the stored panorama, as in graph.json.
function renderView(source, heading) {
  const out = new Uint8Array(W * H * 3);
  const tan = Math.tan((FOV * Math.PI) / 360);
  const lon0 = (heading * Math.PI) / 180;
  const sin0 = Math.sin(lon0), cos0 = Math.cos(lon0);
  for (let y = 0; y < H; y++) {
    const py = (1 - (2 * (y + 0.5)) / H) * tan * (H / W);
    for (let x = 0; x < W; x++) {
      const px = ((2 * (x + 0.5)) / W - 1) * tan;
      const dx = px * cos0 + sin0, dz = cos0 - px * sin0;
      const lon = Math.atan2(dx, dz);
      const lat = Math.atan2(py, Math.hypot(dx, dz));
      const sx = (((lon / (2 * Math.PI) + 0.5) * SOURCE_W) % SOURCE_W + SOURCE_W) % SOURCE_W;
      const sy = clamp((0.5 - lat / Math.PI) * SOURCE_H, 0, SOURCE_H - 1.001);
      const x0 = Math.floor(sx), x1 = (x0 + 1) % SOURCE_W;
      const y0 = Math.floor(sy), y1 = Math.min(y0 + 1, SOURCE_H - 1);
      const fx = sx - x0, fy = sy - y0;
      const to = (y * W + x) * 3;
      for (let c = 0; c < 3; c++) {
        const a = source[(y0 * SOURCE_W + x0) * 3 + c] * (1 - fx) + source[(y0 * SOURCE_W + x1) * 3 + c] * fx;
        const b = source[(y1 * SOURCE_W + x0) * 3 + c] * (1 - fx) + source[(y1 * SOURCE_W + x1) * 3 + c] * fx;
        out[to + c] = Math.round(a * (1 - fy) + b * fy);
      }
    }
  }
  return out;
}

const floatImage = (bytes) => Float32Array.from(bytes, (v) => v / 255);

function downsample(data, width, height, channels) {
  const nextWidth = Math.max(1, Math.ceil(width / 2));
  const nextHeight = Math.max(1, Math.ceil(height / 2));
  const out = new Float32Array(nextWidth * nextHeight * channels);
  for (let y = 0; y < nextHeight; y++) for (let x = 0; x < nextWidth; x++) {
    for (let c = 0; c < channels; c++) {
      let sum = 0, count = 0;
      for (let dy = 0; dy < 2; dy++) for (let dx = 0; dx < 2; dx++) {
        const sx = x * 2 + dx, sy = y * 2 + dy;
        if (sx < width && sy < height) (sum += data[(sy * width + sx) * channels + c]), count++;
      }
      out[(y * nextWidth + x) * channels + c] = sum / count;
    }
  }
  return { data: out, width: nextWidth, height: nextHeight };
}

function upsample(data, width, height, outWidth, outHeight, channels) {
  const out = new Float32Array(outWidth * outHeight * channels);
  for (let y = 0; y < outHeight; y++) for (let x = 0; x < outWidth; x++) {
    const sx = ((x + 0.5) * width) / outWidth - 0.5;
    const sy = ((y + 0.5) * height) / outHeight - 0.5;
    const x0 = clamp(Math.floor(sx), 0, width - 1), x1 = Math.min(x0 + 1, width - 1);
    const y0 = clamp(Math.floor(sy), 0, height - 1), y1 = Math.min(y0 + 1, height - 1);
    const fx = clamp(sx - x0, 0, 1), fy = clamp(sy - y0, 0, 1);
    for (let c = 0; c < channels; c++) {
      const a = data[(y0 * width + x0) * channels + c] * (1 - fx) + data[(y0 * width + x1) * channels + c] * fx;
      const b = data[(y1 * width + x0) * channels + c] * (1 - fx) + data[(y1 * width + x1) * channels + c] * fx;
      out[(y * outWidth + x) * channels + c] = a * (1 - fy) + b * fy;
    }
  }
  return out;
}

function gaussianPyramid(data, width, height, channels) {
  const levels = [{ data, width, height }];
  while (levels.length < PYRAMID_LEVELS && levels.at(-1).width > 2 && levels.at(-1).height > 2) {
    const last = levels.at(-1);
    levels.push(downsample(last.data, last.width, last.height, channels));
  }
  return levels;
}

function laplacianPyramid(gaussian) {
  return gaussian.map((level, i) => {
    if (i === gaussian.length - 1) return { ...level, data: level.data.slice() };
    const next = gaussian[i + 1];
    const expanded = upsample(next.data, next.width, next.height, level.width, level.height, 3);
    return { ...level, data: level.data.map((v, j) => v - expanded[j]) };
  });
}

function multibandBlend(aBytes, bBytes) {
  const ga = gaussianPyramid(floatImage(aBytes), W, H, 3);
  const gb = gaussianPyramid(floatImage(bBytes), W, H, 3);
  const baseMask = new Float32Array(W * H);
  const half = BLEND_SHARE / 2;
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) baseMask[y * W + x] = smoothstep(0.5 - half, 0.5 + half, (x + 0.5) / W);
  const gm = gaussianPyramid(baseMask, W, H, 1);
  const la = laplacianPyramid(ga), lb = laplacianPyramid(gb);
  const blended = la.map((level, i) => {
    const out = new Float32Array(level.data.length);
    for (let p = 0; p < level.width * level.height; p++) {
      const m = gm[i].data[p];
      for (let c = 0; c < 3; c++) {
        const j = p * 3 + c;
        out[j] = level.data[j] * (1 - m) + lb[i].data[j] * m;
      }
    }
    return { ...level, data: out };
  });
  let current = blended.at(-1);
  for (let i = blended.length - 2; i >= 0; i--) {
    const level = blended[i];
    const expanded = upsample(current.data, current.width, current.height, level.width, level.height, 3);
    current = { ...level, data: level.data.map((v, j) => v + expanded[j]) };
  }
  return Uint8Array.from(current.data, (v) => Math.round(clamp(v, 0, 1) * 255));
}

async function saveJpeg(bytes, filename) {
  await sharp(bytes, { raw: { width: W, height: H, channels: 3 } }).jpeg({ quality: 86 }).toFile(path.join(imageRoot, filename));
}

function bestEdge(mode, nodeIndex) {
  const start = mode.edgeStart[nodeIndex], end = mode.edgeStart[nodeIndex + 1];
  let best = -1;
  for (let edge = start; edge < end; edge++) if (best === -1 || mode.edgeCost[edge] < mode.edgeCost[best]) best = edge;
  return best;
}

// Stable round-robin sampling across cities, avoiding a gallery dominated by
// whichever city happens to occur first in graph.json.
const eligible = graph.nodes.map((node, i) => ({ node, i })).filter(({ i }) => modes.every((name) => bestEdge(graph.modes[name], i) !== -1));
const byCity = new Map();
for (const item of eligible) (byCity.get(item.node.city) ?? byCity.set(item.node.city, []).get(item.node.city)).push(item);
for (const members of byCity.values()) members.sort((a, b) => a.node.id.localeCompare(b.node.id));
const cityIds = [...byCity.keys()].sort((a, b) => graph.cities[a].name.localeCompare(graph.cities[b].name));
const queries = [];
for (let round = 0; queries.length < queryCount; round++) {
  let added = false;
  for (const city of cityIds) {
    const item = byCity.get(city)[round];
    if (item) (queries.push(item), added = true);
    if (queries.length === queryCount) break;
  }
  if (!added) break;
}

const labels = { pixels: 'Pixels', clip: 'Pixels + CLIP', dino: 'Pixels + DINOv2', both: 'Pixels + CLIP + DINOv2' };
const esc = (text) => String(text).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[c]);
const rows = [];

console.log(`Generating ${queries.length} queries x ${modes.length} modes from ${graphFile}`);
for (let q = 0; q < queries.length; q++) {
  const { node: query, i: queryIndex } = queries[q];
  const source = await loadPanorama(query.id);
  const cells = [];
  for (const modeName of modes) {
    const mode = graph.modes[modeName];
    const edge = bestEdge(mode, queryIndex);
    const neighborIndex = mode.edgeTo[edge];
    const neighbor = graph.nodes[neighborIndex];
    const target = await loadPanorama(neighbor.id);
    const a = renderView(source, mode.edgeExit[edge]);
    const b = renderView(target, mode.edgeEntry[edge]);
    const blend = multibandBlend(a, b);
    const stem = `${String(q + 1).padStart(2, '0')}-${modeName}`;
    await Promise.all([saveJpeg(a, `${stem}-query.jpg`), saveJpeg(b, `${stem}-neighbor.jpg`), saveJpeg(blend, `${stem}-blend.jpg`)]);
    cells.push({ modeName, neighbor, exit: mode.edgeExit[edge], entry: mode.edgeEntry[edge], stem });
  }
  rows.push({ query, cells });
  console.log(`  ${q + 1}/${queries.length} ${graph.cities[query.city].name} / ${query.id}`);
}

const htmlRows = rows.map(({ query, cells }, q) => `
  <section class="query">
    <header><span class="number">${q + 1}</span><div><strong>${esc(graph.cities[query.city].name)}</strong><code>${esc(query.id)}</code></div></header>
    <div class="modes">
      ${cells.map(({ modeName, neighbor, exit, entry, stem }) => `
        <article>
          <h2>${labels[modeName]}</h2>
          <figure><img loading="lazy" src="images/${stem}-query.jpg"><figcaption>Query at ${exit}&deg;</figcaption></figure>
          <figure><img loading="lazy" src="images/${stem}-neighbor.jpg"><figcaption>${esc(graph.cities[neighbor.city].name)} at ${entry}&deg;</figcaption></figure>
          <figure class="blend"><img loading="lazy" src="images/${stem}-blend.jpg"><figcaption>Multiband blend (width 0.15)</figcaption></figure>
          <code>${esc(neighbor.id)}</code>
        </article>`).join('')}
    </div>
  </section>`).join('');

const html = `<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Worldwalk retrieval mode comparison</title>
<style>
  :root{color-scheme:dark;font-family:Inter,system-ui,sans-serif;background:#0d1015;color:#e9edf3}*{box-sizing:border-box}
  body{margin:0}main{padding:28px;min-width:1120px}nav{position:sticky;top:0;z-index:2;background:#0d1015eF;backdrop-filter:blur(12px);padding:20px 28px;border-bottom:1px solid #29313d}
  h1{font-size:23px;margin:0 0 6px}nav p{color:#9da9b8;margin:0;max-width:900px}.query{display:grid;grid-template-columns:150px 1fr;gap:18px;padding:26px 0;border-bottom:1px solid #252c36}
  .query>header{display:flex;gap:10px;align-items:flex-start}.query>header div{display:flex;flex-direction:column;gap:5px}.number{display:grid;place-items:center;background:#d8a83e;color:#14110a;font-weight:800;border-radius:50%;width:30px;height:30px}
  code{color:#8ea1b8;font-size:11px;overflow-wrap:anywhere}.modes{display:grid;grid-template-columns:repeat(4,minmax(220px,1fr));gap:14px}article{background:#151a21;border:1px solid #2b3440;border-radius:10px;padding:10px;min-width:0}
  h2{font-size:14px;margin:1px 0 10px;color:#f0ca72}figure{margin:0 0 8px;position:relative}img{display:block;width:100%;aspect-ratio:8/5;object-fit:cover;border-radius:5px;background:#090b0e}figcaption{position:absolute;left:5px;bottom:5px;background:#080a0dcc;padding:3px 6px;border-radius:4px;font-size:10px}.blend img{outline:1px solid #d8a83e88}
</style></head><body><nav><h1>Retrieval mode comparison</h1><p>The same query panoramas are shown across all columns. Each mode independently chooses its best cross-city neighbor and seam. Numerical scores are intentionally omitted; all previews use the same seam-centred projection and five-level multiband blend.</p></nav><main>${htmlRows}</main></body></html>`;
fs.writeFileSync(path.join(outputRoot, 'index.html'), html);
console.log(`Wrote ${path.join(outputRoot, 'index.html')}`);

