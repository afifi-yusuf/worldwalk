// Expands the Mapillary dataset with geographically spread downtown panoramas.
// Existing cities below the target use the median of their current positions;
// NEW_CITIES supplies centres for additional cities. Discovery and downloading
// are separate, resumable steps:
//
//   export MAPILLARY_TOKEN=...
//   npm run download-downtown -- --discover
//   npm run download-downtown
//
// Options:
//   --target 50          desired raw panoramas per city
//   --radius-km 3        keep probes/candidates inside the central-city radius
//   --grid 7             probe points per side (small boxes, not one large bbox)
//   --spacing-m 150      preferred spacing; automatically relaxes if necessary
//   --max-per-sequence 2 preferred sequence cap; automatically relaxes if necessary
//   --strict             never relax spacing or sequence limits
//   --probe-m 260        width/height of each API probe box
//   --fill               after diverse tiers, fill the target from any unique IDs
//   --fresh              ignore a compatible discovery checkpoint
//   --existing-only      do not add NEW_CITIES
//   --new-only           do not top up existing cities
//   --cities Paris,Miami only process these exact city names
//
// Output is compatible with prepare-data.mjs:
//   data/mapillary/<city>/<id>.jpg
//   data/mapillary/panos.csv

import fs from 'node:fs';
import path from 'node:path';
import { projectRoot } from './workspace.mjs';

const NEW_CITIES = [
  ['Boston', 42.3601, -71.0589],
  ['Philadelphia', 39.9526, -75.1652],
  ['Montreal', 45.5017, -73.5673],
  ['Seattle', 47.6062, -122.3321],
  ['Portland', 45.5152, -122.6784],
  ['Denver', 39.7392, -104.9903],
  ['Miami', 25.7617, -80.1918],
  ['Austin', 30.2672, -97.7431],
  ['Oslo', 59.9139, 10.7522],
  ['Helsinki', 60.1699, 24.9384],
  ['Warsaw', 52.2297, 21.0122],
  ['Zurich', 47.3769, 8.5417],
  ['Milan', 45.4642, 9.19],
  ['Porto', 41.1579, -8.6291],
  ['Belgrade', 44.7866, 20.4489],
  ['Bucharest', 44.4268, 26.1025],
  ['Cairo', 30.0444, 31.2357],
  ['Casablanca', 33.5731, -7.5898],
  ['Lagos', 6.5244, 3.3792],
  ['Accra', 5.6037, -0.187],
  ['Johannesburg', -26.2041, 28.0473],
  ['Delhi', 28.6139, 77.209],
  ['Mumbai', 19.076, 72.8777],
  ['Bengaluru', 12.9716, 77.5946],
  ['Hong Kong', 22.3193, 114.1694],
  ['Bogota', 4.711, -74.0721],
  ['Santiago', -33.4489, -70.6693],
  ['Rio de Janeiro', -22.9068, -43.1729],
  ['Quito', -0.1807, -78.4678],
  ['Montevideo', -34.9011, -56.1645],
  ['Brisbane', -27.4698, 153.0251],
  ['Perth', -31.9523, 115.8613],
];

const arg = (name, fallback) => {
  const i = process.argv.indexOf(`--${name}`);
  return i === -1 ? fallback : process.argv[i + 1];
};
const numberArg = (name, fallback) => {
  const value = Number(arg(name, fallback));
  if (!Number.isFinite(value) || value <= 0) throw new Error(`--${name} must be a positive number.`);
  return value;
};
const TARGET = Math.floor(numberArg('target', 50));
const RADIUS_KM = numberArg('radius-km', 3);
const GRID = Math.floor(numberArg('grid', 7));
const PREFERRED_SPACING_M = numberArg('spacing-m', 150);
const PREFERRED_PER_SEQUENCE = Math.floor(numberArg('max-per-sequence', 2));
const PROBE_SIZE_M = numberArg('probe-m', 260);
const STRICT = process.argv.includes('--strict');
const FILL = process.argv.includes('--fill');
const FRESH = process.argv.includes('--fresh');
const DISCOVER = process.argv.includes('--discover');
const EXISTING_ONLY = process.argv.includes('--existing-only');
const NEW_ONLY = process.argv.includes('--new-only');
if (EXISTING_ONLY && NEW_ONLY) throw new Error('--existing-only and --new-only cannot be combined.');
const requested = arg('cities', '').split(',').map((name) => name.trim()).filter(Boolean);
const requestedSet = requested.length ? new Set(requested) : null;

const token = process.env.MAPILLARY_TOKEN;
if (!token) {
  console.error('MAPILLARY_TOKEN is missing. In WSL: read -s -p "Mapillary token: " MAPILLARY_TOKEN; echo; export MAPILLARY_TOKEN');
  process.exit(1);
}

const outDir = path.join(projectRoot, 'data', 'mapillary');
const csvFile = path.join(outDir, 'panos.csv');
const candidatesFile = path.join(outDir, 'downtown-candidates.json');
const COLUMNS = ['panorama_id', 'file', 'lat', 'lon', 'heading', 'place', 'captured', 'creator', 'sequence', 'tilt', 'landmark', 'rx', 'ry', 'rz'];
const FIELDS = 'id,computed_geometry,geometry,computed_compass_angle,compass_angle,computed_rotation,captured_at,sequence,width,height,camera_type,creator';
const MIN_WIDTH = 4096;
const MIN_YEAR = 2017;
const QUERY_PARALLEL = 12;
const DOWNLOAD_PARALLEL = 8;
const headers = { Authorization: `OAuth ${token}` };

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
const slug = (name) => name.normalize('NFD').replace(/[^\w ]/g, '').replace(/ /g, '-').toLowerCase();

function readRows() {
  if (!fs.existsSync(csvFile)) return [];
  const [header, ...lines] = fs.readFileSync(csvFile, 'utf8').split(/\r?\n/).filter((line) => line.trim());
  const columns = header.split(',');
  return lines.map((line) => {
    const cells = line.split(',');
    return Object.fromEntries(columns.map((column, i) => [column, cells[i] ?? '']));
  });
}

function writeRows(rows) {
  const text = [COLUMNS.join(','), ...rows.map((row) => COLUMNS.map((column) => String(row[column] ?? '').replace(/,/g, ' ')).join(','))].join('\n') + '\n';
  fs.mkdirSync(outDir, { recursive: true });
  fs.writeFileSync(`${csvFile}.part`, text);
  fs.renameSync(`${csvFile}.part`, csvFile);
}

async function api(url, attempts = 3) {
  for (let attempt = 1; attempt <= attempts; attempt++) {
    try {
      const response = await fetch(url, { headers, signal: AbortSignal.timeout(45_000) });
      if (response.status === 429) {
        await sleep(15_000 * attempt);
        continue;
      }
      const body = await response.json();
      if (response.ok) return body;
      if (attempt === attempts) return { error: body.error ?? { message: `HTTP ${response.status}` } };
    } catch (error) {
      if (attempt === attempts) return { error: { message: String(error) } };
    }
    await sleep(1000 * attempt);
  }
  return { error: { message: 'request failed' } };
}

function metres(latA, lonA, latB, lonB) {
  const rad = Math.PI / 180;
  const h = Math.sin(((latB - latA) * rad) / 2) ** 2 + Math.cos(latA * rad) * Math.cos(latB * rad) * Math.sin(((lonB - lonA) * rad) / 2) ** 2;
  return 2 * 6371000 * Math.asin(Math.sqrt(h));
}

function median(values) {
  const sorted = [...values].sort((a, b) => a - b);
  const middle = sorted.length >> 1;
  return sorted.length % 2 ? sorted[middle] : (sorted[middle - 1] + sorted[middle]) / 2;
}

function tiltDegrees(rotation) {
  if (!rotation) return '';
  const angle = Math.hypot(...rotation);
  if (angle < 1e-9) return 0;
  const [x, y, z] = rotation.map((value) => value / angle);
  const upY = y * z * (1 - Math.cos(angle)) - x * Math.sin(angle);
  return Number(((Math.acos(Math.max(-1, Math.min(1, -upY))) * 180) / Math.PI).toFixed(1));
}

// Stable shuffle so repeated discovery probes cities in the same order.
function shuffled(items, text) {
  let seed = [...text].reduce((value, character) => (value * 31 + character.charCodeAt(0)) >>> 0, 2166136261);
  const out = [...items];
  for (let i = out.length - 1; i > 0; i--) {
    seed = (seed * 1664525 + 1013904223) >>> 0;
    const j = seed % (i + 1);
    [out[i], out[j]] = [out[j], out[i]];
  }
  return out;
}

async function pool(items, size, worker) {
  let next = 0;
  await Promise.all(Array.from({ length: Math.min(size, items.length) }, async () => {
    for (let i = next++; i < items.length; i = next++) await worker(items[i], i);
  }));
}

function cityTasks(rows) {
  const byCity = new Map();
  for (const row of rows) {
    const lat = Number(row.lat), lon = Number(row.lon);
    if (!row.place || !Number.isFinite(lat) || !Number.isFinite(lon)) continue;
    (byCity.get(row.place) ?? byCity.set(row.place, []).get(row.place)).push({ lat, lon });
  }
  const tasks = [];
  if (!NEW_ONLY) {
    for (const [city, positions] of byCity) {
      if (positions.length >= TARGET) continue;
      tasks.push({ city, lat: median(positions.map((point) => point.lat)), lon: median(positions.map((point) => point.lon)), existing: positions.length, source: 'existing' });
    }
  }
  if (!EXISTING_ONLY) {
    for (const [city, lat, lon] of NEW_CITIES) {
      const positions = byCity.get(city) ?? [];
      if (positions.length >= TARGET || tasks.some((task) => task.city === city)) continue;
      tasks.push({ city, lat, lon, existing: positions.length, source: 'new' });
    }
  }
  const filtered = requestedSet ? tasks.filter((task) => requestedSet.has(task.city)) : tasks;
  if (requestedSet) {
    const found = new Set(filtered.map((task) => task.city));
    const missing = requested.filter((city) => !found.has(city));
    if (missing.length) console.warn(`Not scheduled (already at target or unknown): ${missing.join(', ')}`);
  }
  return filtered.sort((a, b) => a.existing - b.existing || a.city.localeCompare(b.city));
}

function probes(task) {
  const points = [];
  for (let y = 0; y < GRID; y++) for (let x = 0; x < GRID; x++) {
    const northKm = GRID === 1 ? 0 : ((y / (GRID - 1)) * 2 - 1) * RADIUS_KM;
    const eastKm = GRID === 1 ? 0 : ((x / (GRID - 1)) * 2 - 1) * RADIUS_KM;
    if (Math.hypot(northKm, eastKm) > RADIUS_KM * 1.08) continue;
    points.push({
      lat: task.lat + northKm / 111.32,
      lon: task.lon + eastKm / (111.32 * Math.cos((task.lat * Math.PI) / 180)),
    });
  }
  return shuffled(points, task.city);
}

async function queryProbe(point) {
  const latHalf = (PROBE_SIZE_M / 2) / 111_320;
  const lonHalf = latHalf / Math.cos((point.lat * Math.PI) / 180);
  for (const scale of [1, 0.5, 0.25]) {
    const bbox = [point.lon - lonHalf * scale, point.lat - latHalf * scale, point.lon + lonHalf * scale, point.lat + latHalf * scale]
      .map((value) => value.toFixed(6)).join(',');
    const result = await api(`https://graph.mapillary.com/images?fields=${FIELDS}&is_pano=true&limit=100&bbox=${bbox}`, 2);
    if (!result.error) return result.data ?? [];
  }
  return null;
}

function usable(image, task) {
  const point = (image.computed_geometry ?? image.geometry)?.coordinates;
  const heading = image.computed_compass_angle ?? image.compass_angle;
  if (!point || heading === undefined || !image.width || !image.height) return null;
  if (image.width < MIN_WIDTH || Math.abs(image.width - 2 * image.height) > 4) return null;
  if (new Date(image.captured_at).getUTCFullYear() < MIN_YEAR) return null;
  if (metres(task.lat, task.lon, point[1], point[0]) > RADIUS_KM * 1100) return null;
  return {
    id: String(image.id), lat: point[1], lon: point[0], heading: Number(heading.toFixed(1)),
    captured: new Date(image.captured_at).toISOString().slice(0, 10),
    sequence: image.sequence ?? '', creator: image.creator?.username ?? '',
    tilt: tiltDegrees(image.computed_rotation), rotation: image.computed_rotation ?? null,
  };
}

function selectSpread(task, found, rows) {
  const existing = rows.filter((row) => row.place === task.city).map((row) => ({ lat: Number(row.lat), lon: Number(row.lon), sequence: row.sequence }));
  const sequenceCounts = new Map();
  for (const point of existing) if (point.sequence) sequenceCounts.set(point.sequence, (sequenceCounts.get(point.sequence) ?? 0) + 1);
  const selected = [], candidates = [...found.values()];
  const needed = Math.max(0, TARGET - existing.length);
  const tiers = STRICT
    ? [{ spacing: PREFERRED_SPACING_M, perSequence: PREFERRED_PER_SEQUENCE }]
    : [
        { spacing: PREFERRED_SPACING_M, perSequence: PREFERRED_PER_SEQUENCE },
        { spacing: Math.min(PREFERRED_SPACING_M, 100), perSequence: Math.max(PREFERRED_PER_SEQUENCE, 5) },
        { spacing: Math.min(PREFERRED_SPACING_M, 60), perSequence: Math.max(PREFERRED_PER_SEQUENCE, 8) },
        ...(FILL ? [{ spacing: 0, perSequence: TARGET }] : []),
      ];
  for (const tier of tiers) {
    while (selected.length < needed) {
      // Scores may legitimately be negative once spacing is relaxed to zero:
      // a candidate close to an existing point receives the centre-distance
      // penalty below.  Starting at -1 incorrectly made the --fill tier stop
      // even when hundreds of valid candidates remained.
      let best = null, bestDistance = -Infinity;
      for (const candidate of candidates) {
        if (selected.includes(candidate)) continue;
        if (candidate.sequence && (sequenceCounts.get(candidate.sequence) ?? 0) >= tier.perSequence) continue;
        const against = existing.concat(selected);
        const nearest = against.length ? Math.min(...against.map((point) => metres(candidate.lat, candidate.lon, point.lat, point.lon))) : Infinity;
        if (nearest < tier.spacing) continue;
        // Prefer coverage, with a small pull toward the centre so the result
        // remains downtown rather than collecting only the outside ring.
        const centre = metres(task.lat, task.lon, candidate.lat, candidate.lon);
        const score = (Number.isFinite(nearest) ? nearest : RADIUS_KM * 1000) - 0.12 * centre;
        if (score > bestDistance) (best = candidate), (bestDistance = score);
      }
      if (!best) break;
      selected.push(best);
      if (best.sequence) sequenceCounts.set(best.sequence, (sequenceCounts.get(best.sequence) ?? 0) + 1);
    }
    if (selected.length >= needed) break;
  }
  return selected;
}

async function discover() {
  const rows = readRows();
  const have = new Set(rows.map((row) => row.panorama_id.replace(/^m/, '')));
  const tasks = cityTasks(rows);
  if (!tasks.length) return console.log(`No cities scheduled: each requested city is already at ${TARGET}, excluded by the chosen mode, or unknown.`);
  const config = JSON.stringify({
    target: TARGET, radiusKm: RADIUS_KM, grid: GRID,
    spacingM: PREFERRED_SPACING_M, perSequence: PREFERRED_PER_SEQUENCE,
    probeM: PROBE_SIZE_M, strict: STRICT, fill: FILL,
    existingOnly: EXISTING_ONLY, newOnly: NEW_ONLY,
    requested: [...(requestedSet ?? [])].sort(),
  });
  let output = [];
  if (!FRESH && fs.existsSync(candidatesFile)) {
    try {
      const previous = JSON.parse(fs.readFileSync(candidatesFile, 'utf8'));
      if (previous.config === config) output = previous.cities ?? [];
    } catch {
      // A truncated or older candidate file is replaced at the first checkpoint.
    }
  }
  const scheduled = new Set(tasks.map((task) => task.city));
  output = output.filter((city) => scheduled.has(city.city));
  const completed = new Set(output.map((city) => city.city));
  for (const city of output) for (const image of city.images) have.add(image.id);
  const pending = tasks.filter((task) => !completed.has(task.city));
  const save = (complete) => {
    fs.mkdirSync(outDir, { recursive: true });
    fs.writeFileSync(candidatesFile, JSON.stringify({
      created: new Date().toISOString(), config, complete,
      target: TARGET, radiusKm: RADIUS_KM, cities: output,
    }, null, 1));
  };
  console.log(
    `Discovering ${tasks.length} downtowns (${completed.size} resumed, ${pending.length} pending); ` +
    `target ${TARGET}/city, radius ${RADIUS_KM} km, ${GRID}x${GRID} probes; ` +
    `${PROBE_SIZE_M} m boxes; ${PREFERRED_SPACING_M} m and ${PREFERRED_PER_SEQUENCE}/sequence preferred` +
    `${STRICT ? ' (strict)' : FILL ? ', then volume fill' : ', relaxed only to improve coverage'}`
  );
  for (let t = 0; t < pending.length; t++) {
    const task = pending[t], found = new Map();
    const cells = probes(task);
    let errors = 0;
    // Query in small batches and stop once the pool is comfortably larger
    // than the number needed for spacing/sequence selection.
    const desiredPool = Math.max(40, (TARGET - task.existing) * 4);
    for (let at = 0; at < cells.length && found.size < desiredPool; at += QUERY_PARALLEL) {
      await pool(cells.slice(at, at + QUERY_PARALLEL), QUERY_PARALLEL, async (point) => {
        const images = await queryProbe(point);
        if (images === null) return void errors++;
        for (const image of images) {
          if (have.has(String(image.id))) continue;
          const candidate = usable(image, task);
          if (candidate) found.set(candidate.id, candidate);
        }
      });
    }
    const selected = selectSpread(task, found, rows);
    for (const image of selected) have.add(image.id); // do not assign one panorama to overlapping city searches
    output.push({ ...task, target: TARGET, candidates: found.size, errors, images: selected });
    save(false);
    console.log(`${String(completed.size + t + 1).padStart(2)}/${tasks.length} ${task.city.padEnd(20)} ${String(task.existing).padStart(3)} existing + ${String(selected.length).padStart(3)} selected (${found.size} candidates${errors ? `, ${errors} failed probes` : ''})`);
  }
  save(true);
  const count = output.reduce((sum, city) => sum + city.images.length, 0);
  console.log(`\nSelected ${count} new panoramas. Review ${candidatesFile}, then run the same command without --discover to download.`);
}

async function downloadOne(id, file) {
  if (fs.existsSync(file) && fs.statSync(file).size > 100_000) return true;
  const info = await api(`https://graph.mapillary.com/${id}?fields=thumb_original_url`);
  if (!info.thumb_original_url) return false;
  for (let attempt = 1; attempt <= 3; attempt++) {
    try {
      const response = await fetch(info.thumb_original_url, { signal: AbortSignal.timeout(120_000) });
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      const bytes = Buffer.from(await response.arrayBuffer());
      if (bytes.length < 100_000) throw new Error('download too small');
      fs.mkdirSync(path.dirname(file), { recursive: true });
      fs.writeFileSync(`${file}.part`, bytes);
      fs.renameSync(`${file}.part`, file);
      return true;
    } catch {
      await sleep(1000 * attempt);
    }
  }
  return false;
}

async function download() {
  if (!fs.existsSync(candidatesFile)) {
    console.error('No downtown candidate file. Run with --discover first.');
    process.exit(1);
  }
  const plan = JSON.parse(fs.readFileSync(candidatesFile, 'utf8'));
  const rows = readRows();
  const have = new Set(rows.map((row) => row.panorama_id));
  const todo = [];
  for (const city of plan.cities) for (const image of city.images) {
    const id = `m${image.id}`;
    if (have.has(id)) continue;
    have.add(id);
    todo.push({ city: city.city, image });
  }
  console.log(`${todo.length} new panoramas to download (${rows.length} already listed)`);
  let done = 0, failed = 0;
  await pool(todo, DOWNLOAD_PARALLEL, async ({ city, image }) => {
    const relative = `${slug(city)}/${image.id}.jpg`;
    if (!(await downloadOne(image.id, path.join(outDir, relative)))) {
      failed++;
    } else {
      const [rx, ry, rz] = image.rotation ?? ['', '', ''];
      rows.push({
        panorama_id: `m${image.id}`, file: relative, lat: image.lat, lon: image.lon,
        heading: image.heading, place: city, captured: image.captured,
        creator: image.creator, sequence: image.sequence, tilt: image.tilt,
        landmark: '', rx, ry, rz,
      });
    }
    done++;
    if (done % 25 === 0 || done === todo.length) {
      writeRows(rows);
      console.log(`${done}/${todo.length}${failed ? ` (${failed} failed)` : ''}`);
    }
  });
  writeRows(rows);
  console.log(`Done: ${rows.length} total panoramas in panos.csv${failed ? `; ${failed} failed, rerun to retry` : ''}. Nothing was uploaded to R2.`);
}

await (DISCOVER ? discover() : download());

