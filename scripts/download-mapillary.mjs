// Downloads 360° street panoramas from Mapillary around famous landmarks.
//
//   node scripts/download-mapillary.mjs --discover   find candidates only (no image downloads)
//   node scripts/download-mapillary.mjs --discover --retry-empty   search wider where nothing was found
//   node scripts/download-mapillary.mjs              download what discovery selected
//   node scripts/download-mapillary.mjs --backfill   fetch the camera rotation for rows that lack it
//   options: --per-landmark 24
//
// Needs MAPILLARY_TOKEN in secrets.env. Images are CC BY-SA 4.0 and must be
// credited to Mapillary and the contributor; the creator's username is kept
// in panos.csv for that.
//
// Discovery searches a few hundred metres around each landmark in
// scripts/landmarks.mjs and keeps the closest panoramas that are full
// resolution, at least MIN_SPACING_M apart, and at most MAX_PER_SEQUENCE from
// any one capture run.
//
// Downloading adds to what is already there: rows already in panos.csv stay.
//
// Output: data/mapillary/<city>/<id>.jpg and data/mapillary/panos.csv

import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { LANDMARKS } from './landmarks.mjs';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const outDir = path.join(root, 'data', 'mapillary');
const candidatesFile = path.join(outDir, 'landmarks.json');
const csvFile = path.join(outDir, 'panos.csv');
const COLUMNS = ['panorama_id', 'file', 'lat', 'lon', 'heading', 'place', 'captured', 'creator', 'sequence', 'tilt', 'landmark', 'rx', 'ry', 'rz'];

const arg = (name, fallback) => {
  const i = process.argv.indexOf(`--${name}`);
  return i === -1 ? fallback : Number(process.argv[i + 1]);
};
const PER_LANDMARK = arg('per-landmark', 24);
const MIN_WIDTH = 4096;
const MIN_YEAR = 2017;
const MIN_SPACING_M = 30;
const MAX_PER_SEQUENCE = 3;
const CELL_DEG = 0.002; // about 200 m
// Cells per side, centred on the landmark. --retry-empty looks further out
// around the landmarks that had nothing nearby.
const RETRY_EMPTY = process.argv.includes('--retry-empty');
const GRID = RETRY_EMPTY ? 9 : 3;
const PARALLEL_QUERIES = 24;

const secrets = Object.fromEntries(
  fs.readFileSync(path.join(root, 'secrets.env'), 'utf8')
    .split(/\r?\n/)
    .map((line) => line.match(/^\s*(\w+)\s*=\s*(.*?)\s*$/))
    .filter(Boolean)
    .map((m) => [m[1], m[2].replace(/^(['"])(.*)\1$/, '$2')])
);
if (!secrets.MAPILLARY_TOKEN) {
  console.error('Add MAPILLARY_TOKEN=... to secrets.env first.');
  process.exit(1);
}
// The token goes in a header so it never appears in a URL.
const headers = { Authorization: `OAuth ${secrets.MAPILLARY_TOKEN}` };

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
const slug = (name) => name.normalize('NFD').replace(/[^\w ]/g, '').replace(/ /g, '-').toLowerCase();

async function api(url, attempts = 3) {
  for (let attempt = 1; ; attempt++) {
    try {
      const response = await fetch(url, { headers, signal: AbortSignal.timeout(45_000) });
      if (response.status === 429) {
        await sleep(15_000);
        continue;
      }
      const body = await response.json();
      if (response.ok) return body;
      if (attempt >= attempts) return { error: body.error ?? { message: `HTTP ${response.status}` } };
    } catch (error) {
      if (attempt >= attempts) return { error: { message: String(error) } };
    }
    await sleep(800 * attempt);
  }
}

function metres(latA, lonA, latB, lonB) {
  const rad = Math.PI / 180;
  const h =
    Math.sin(((latB - latA) * rad) / 2) ** 2 +
    Math.cos(latA * rad) * Math.cos(latB * rad) * Math.sin(((lonB - lonA) * rad) / 2) ** 2;
  return 2 * 6371000 * Math.asin(Math.sqrt(h));
}

// ---- discovery -------------------------------------------------------------

const FIELDS = 'id,computed_geometry,geometry,computed_compass_angle,compass_angle,computed_rotation,captured_at,sequence,width,height,camera_type,creator';

// Degrees between the camera's up direction and true up, from Mapillary's
// reconstructed rotation (an angle-axis vector, world to camera, with the
// camera's y axis pointing down). Empty when Mapillary has no reconstruction.
function tiltDegrees(rotation) {
  if (!rotation) return '';
  const angle = Math.hypot(...rotation);
  if (angle < 1e-9) return 0;
  const [x, y, z] = rotation.map((v) => v / angle);
  const upY = y * z * (1 - Math.cos(angle)) - x * Math.sin(angle); // y of world-up seen from the camera
  return Number(((Math.acos(Math.max(-1, Math.min(1, -upY))) * 180) / Math.PI).toFixed(1));
}

async function discoverLandmark([city, landmark, lat, lon]) {
  const widen = 1 / Math.cos((lat * Math.PI) / 180);
  const found = new Map();
  let errors = 0;
  const cells = [];
  for (let i = 0; i < GRID; i++) for (let j = 0; j < GRID; j++) cells.push([i - GRID / 2, j - GRID / 2]);
  await Promise.all(
    cells.map(async ([i, j]) => {
      const south = lat + i * CELL_DEG;
      const west = lon + j * CELL_DEG * widen;
      let result = null;
      // Mapillary fails on boxes that hold too much; a smaller one at the same corner usually works.
      for (const [scale, limit] of [[1, 100], [0.5, 50], [0.25, 25]]) {
        const bbox = [west, south, west + CELL_DEG * widen * scale, south + CELL_DEG * scale].map((v) => v.toFixed(6)).join(',');
        result = await slot(() => api(`https://graph.mapillary.com/images?fields=${FIELDS}&is_pano=true&limit=${limit}&bbox=${bbox}`, 2));
        if (!result.error) break;
      }
      if (result.error) return void errors++;
      for (const image of result.data) found.set(image.id, image);
    })
  );

  const usable = [];
  for (const image of found.values()) {
    const point = (image.computed_geometry ?? image.geometry)?.coordinates;
    const heading = image.computed_compass_angle ?? image.compass_angle;
    if (!point || heading === undefined) continue;
    if (image.width < MIN_WIDTH || Math.abs(image.width - 2 * image.height) > 4) continue;
    if (new Date(image.captured_at).getUTCFullYear() < MIN_YEAR) continue;
    usable.push({ image, point, heading, away: metres(lat, lon, point[1], point[0]) });
  }
  // Closest to the landmark first.
  usable.sort((a, b) => a.away - b.away);
  const kept = [];
  const perSequence = new Map();
  for (const { image, point, heading } of usable) {
    if (kept.length >= PER_LANDMARK) break;
    if ((perSequence.get(image.sequence) ?? 0) >= MAX_PER_SEQUENCE) continue;
    if (kept.some((k) => metres(k.lat, k.lon, point[1], point[0]) < MIN_SPACING_M)) continue;
    perSequence.set(image.sequence, (perSequence.get(image.sequence) ?? 0) + 1);
    kept.push({
      id: image.id,
      lat: point[1],
      lon: point[0],
      heading: Number(heading.toFixed(1)),
      captured: new Date(image.captured_at).toISOString().slice(0, 10),
      sequence: image.sequence,
      creator: image.creator?.username ?? '',
      tilt: tiltDegrees(image.computed_rotation),
      rotation: image.computed_rotation ?? null,
    });
  }
  console.log(`${`${city}: ${landmark}`.padEnd(44)} ${String(kept.length).padStart(3)} kept of ${usable.length} usable${errors ? ` (${errors} of ${cells.length} boxes failed)` : ''}`);
  return { city, landmark, lat, lon, images: kept };
}

// At most PARALLEL_QUERIES searches in flight at once.
let running = 0;
const waiting = [];
async function slot(task) {
  if (running >= PARALLEL_QUERIES) await new Promise((resolve) => waiting.push(resolve));
  running++;
  try {
    return await task();
  } finally {
    running--;
    waiting.shift()?.();
  }
}

async function discover() {
  const before = RETRY_EMPTY && fs.existsSync(candidatesFile) ? JSON.parse(fs.readFileSync(candidatesFile, 'utf8')).landmarks : [];
  const found = new Map(before.filter((l) => l.images.length).map((l) => [`${l.city}|${l.landmark}`, l]));
  const landmarks = await Promise.all(LANDMARKS.map((l) => found.get(`${l[0]}|${l[1]}`) ?? discoverLandmark(l)));
  fs.mkdirSync(outDir, { recursive: true });
  fs.writeFileSync(candidatesFile, JSON.stringify({ landmarks }, null, 1));
  const total = landmarks.reduce((sum, l) => sum + l.images.length, 0);
  const empty = landmarks.filter((l) => !l.images.length).map((l) => `${l.city}: ${l.landmark}`);
  console.log(`\n${total} panoramas around ${landmarks.length - empty.length} landmarks in ${new Set(landmarks.filter((l) => l.images.length).map((l) => l.city)).size} cities.`);
  if (empty.length) console.log(`Nothing found for: ${empty.join('; ')}`);
  console.log('Run without --discover to download them.');
}

// ---- panos.csv -------------------------------------------------------------

function readRows() {
  if (!fs.existsSync(csvFile)) return [];
  const [header, ...lines] = fs.readFileSync(csvFile, 'utf8').split(/\r?\n/).filter((l) => l.trim());
  const cols = header.split(',');
  return lines.map((line) => {
    const cells = line.split(',');
    return Object.fromEntries(cols.map((c, i) => [c, cells[i] ?? '']));
  });
}

function writeRows(rows) {
  const text = [COLUMNS.join(','), ...rows.map((row) => COLUMNS.map((c) => String(row[c] ?? '').replace(/,/g, ' ')).join(','))].join('\n') + '\n';
  fs.writeFileSync(csvFile + '.part', text);
  fs.renameSync(csvFile + '.part', csvFile);
}

// ---- download --------------------------------------------------------------

async function downloadOne(id, file) {
  if (fs.existsSync(file) && fs.statSync(file).size > 100_000) return true;
  const info = await api(`https://graph.mapillary.com/${id}?fields=thumb_original_url`);
  if (!info.thumb_original_url) return false;
  for (let attempt = 1; attempt <= 3; attempt++) {
    try {
      const response = await fetch(info.thumb_original_url, { signal: AbortSignal.timeout(120_000) }); // signed CDN link, no token needed
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      const bytes = Buffer.from(await response.arrayBuffer());
      if (bytes.length < 100_000) throw new Error('too small');
      fs.writeFileSync(`${file}.part`, bytes);
      fs.renameSync(`${file}.part`, file);
      return true;
    } catch {
      await sleep(1000 * attempt);
    }
  }
  return false;
}

async function pool(items, size, worker) {
  let next = 0, done = 0;
  await Promise.all(
    Array.from({ length: size }, async () => {
      for (let i = next++; i < items.length; i = next++) {
        await worker(items[i]);
        if (++done % 25 === 0 || done === items.length) console.log(`${done}/${items.length}`);
      }
    })
  );
}

async function download() {
  if (!fs.existsSync(candidatesFile)) {
    console.error('Run with --discover first.');
    process.exit(1);
  }
  const { landmarks } = JSON.parse(fs.readFileSync(candidatesFile, 'utf8'));
  const rows = readRows();
  const have = new Set(rows.map((row) => row.panorama_id));
  const todo = [];
  for (const { city, landmark, images } of landmarks) {
    for (const image of images) {
      if (have.has(`m${image.id}`)) continue;
      have.add(`m${image.id}`);
      todo.push({ city, landmark, image });
    }
  }
  console.log(`${todo.length} panoramas to download (${rows.length} already listed)`);
  let failed = 0;
  await pool(todo, 8, async ({ city, landmark, image }) => {
    const file = `${slug(city)}/${image.id}.jpg`;
    fs.mkdirSync(path.join(outDir, slug(city)), { recursive: true });
    if (!(await downloadOne(image.id, path.join(outDir, file)))) return void failed++;
    const [rx, ry, rz] = image.rotation ?? ['', '', ''];
    rows.push({ panorama_id: `m${image.id}`, file, lat: image.lat, lon: image.lon, heading: image.heading, place: city, captured: image.captured, creator: image.creator, sequence: image.sequence, tilt: image.tilt, landmark, rx, ry, rz });
    if (rows.length % 100 === 0) writeRows(rows); // so an interrupted run keeps its progress
  });
  writeRows(rows);
  console.log(`\n${rows.length} panoramas listed in data/mapillary/panos.csv${failed ? `; ${failed} downloads failed, run again to retry` : ''}`);
}

// Rows written before the rotation was kept only have the tilt angle.
async function backfill() {
  const rows = readRows();
  const todo = rows.filter((row) => row.rx === undefined || row.rx === '');
  console.log(`${todo.length} rows without a rotation`);
  let missing = 0;
  await pool(todo, 12, async (row) => {
    const info = await api(`https://graph.mapillary.com/${row.panorama_id.slice(1)}?fields=computed_rotation`);
    if (!info.computed_rotation) return void missing++;
    [row.rx, row.ry, row.rz] = info.computed_rotation;
  });
  writeRows(rows);
  console.log(`Done; Mapillary has no rotation for ${missing}.`);
}

await (process.argv.includes('--discover') ? discover() : process.argv.includes('--backfill') ? backfill() : download());
