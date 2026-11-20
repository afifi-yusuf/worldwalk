// Downloads 360° street panoramas from Mapillary for a set of cities.
//
//   node scripts/download-mapillary.mjs --discover          find candidates only (no image downloads)
//   node scripts/download-mapillary.mjs                     download what discovery selected
//   options: --cities 12   --per-city 100
//
// Needs MAPILLARY_TOKEN in secrets.env. Images are CC BY-SA 4.0 and must be
// credited to Mapillary and the contributor; the creator's username is kept
// in panos.csv for that.
//
// Discovery samples small boxes around each city centre and keeps panoramas
// that are full resolution, at least MIN_SPACING_M apart, and at most
// MAX_PER_SEQUENCE from any one capture run, so a city is covered by many
// different streets instead of one drive.
//
// Output: data/mapillary/<city>/<id>.jpg and data/mapillary/panos.csv

import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const outDir = path.join(root, 'data', 'mapillary');
const candidatesFile = path.join(outDir, 'candidates.json');

const arg = (name, fallback) => {
  const i = process.argv.indexOf(`--${name}`);
  return i === -1 ? fallback : Number(process.argv[i + 1]);
};
const CITY_COUNT = arg('cities', 12);
const PER_CITY = arg('per-city', 100);
const SPARE = 1.15; // extra candidates per city in case some downloads fail
const MIN_WIDTH = 4096;
const MIN_YEAR = 2017;
const MIN_SPACING_M = 80;
const MAX_PER_SEQUENCE = 3;
const BOX_DEG = 0.004; // about 400 m
const REACH_DEG = 0.045; // sample within about 5 km of the centre
const MAX_QUERIES = 90; // per city; a dense area can take 5-20 s per query

// [name, latitude, longitude] of a central, well-travelled point.
const CITIES = [
  ['Paris', 48.8566, 2.3522],
  ['Amsterdam', 52.3676, 4.9041],
  ['London', 51.5072, -0.1276],
  ['Berlin', 52.52, 13.405],
  ['Stockholm', 59.3293, 18.0686],
  ['Barcelona', 41.3851, 2.1734],
  ['Rome', 41.9028, 12.4964],
  ['Lisbon', 38.7223, -9.1393],
  ['Istanbul', 41.0082, 28.9784],
  ['Tokyo', 35.6595, 139.7006],
  ['Seoul', 37.5665, 126.978],
  ['Bangkok', 13.7563, 100.5018],
  ['Singapore', 1.2903, 103.8519],
  ['Mumbai', 19.076, 72.8777],
  ['Sydney', -33.8688, 151.2093],
  ['Melbourne', -37.8136, 144.9631],
  ['San Francisco', 37.7749, -122.4194],
  ['New York', 40.7484, -73.9857],
  ['Vancouver', 49.2827, -123.1207],
  ['Mexico City', 19.4326, -99.1332],
  ['São Paulo', -23.5505, -46.6333],
  ['Buenos Aires', -34.6037, -58.3816],
  ['Cape Town', -33.9249, 18.4241],
  ['Nairobi', -1.2921, 36.8219],
];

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

async function discoverCity([name, lat, lon], wanted) {
  let seed = [...name].reduce((sum, ch) => sum * 31 + ch.charCodeAt(0), 7) >>> 0;
  const random = () => ((seed = (seed * 1664525 + 1013904223) >>> 0) + 0.5) / 4294967296;

  const kept = [];
  const seen = new Set();
  const perSequence = new Map();
  let queries = 0, errors = 0;

  const stream = async () => {
  while (kept.length < wanted && queries < MAX_QUERIES) {
    queries++;
    // Boxes cluster towards the centre, where coverage is densest.
    const south = lat + (random() + random() - 1) * REACH_DEG;
    const west = lon + ((random() + random() - 1) * REACH_DEG) / Math.cos((lat * Math.PI) / 180);
    let result = null;
    for (const [size, limit] of [[BOX_DEG, 100], [BOX_DEG / 2, 50], [BOX_DEG / 4, 25]]) {
      const bbox = [west, south, west + size, south + size].map((v) => v.toFixed(6)).join(',');
      result = await api(`https://graph.mapillary.com/images?fields=${FIELDS}&is_pano=true&limit=${limit}&bbox=${bbox}`, 2);
      if (!result.error) break;
    }
    if (result.error) {
      errors++;
      continue;
    }
    // Take images in a shuffled order so one sequence does not fill the quota.
    const images = result.data.map((image) => [random(), image]).sort((a, b) => a[0] - b[0]).map(([, image]) => image);
    for (const image of images) {
      if (seen.has(image.id)) continue;
      seen.add(image.id);
      const point = (image.computed_geometry ?? image.geometry)?.coordinates;
      const heading = image.computed_compass_angle ?? image.compass_angle;
      if (!point || heading === undefined) continue;
      if (image.width < MIN_WIDTH || Math.abs(image.width - 2 * image.height) > 4) continue;
      if (new Date(image.captured_at).getUTCFullYear() < MIN_YEAR) continue;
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
        width: image.width,
        tilt: tiltDegrees(image.computed_rotation),
      });
      if (kept.length >= wanted) break;
    }
    if (queries % 10 === 0) console.log(`  ${name}: ${kept.length}/${wanted} after ${queries} queries`);
  }
  };
  await Promise.all([stream(), stream(), stream()]);
  kept.length = Math.min(kept.length, wanted);
  console.log(`${name.padEnd(14)} ${String(kept.length).padStart(4)} panoramas from ${perSequence.size} sequences (${queries} queries, ${errors} failed)`);
  return { name, images: kept };
}

async function discover() {
  const wanted = Math.ceil(PER_CITY * SPARE);
  const results = [];
  // Every city at once: the queries are slow but independent.
  await Promise.all(CITIES.map(async (city) => results.push(await discoverCity(city, wanted))));
  // Keep the cities with the most usable panoramas, in the listed order.
  const chosen = new Set(
    [...results].sort((a, b) => Math.min(b.images.length, PER_CITY) - Math.min(a.images.length, PER_CITY)).slice(0, CITY_COUNT).map((r) => r.name)
  );
  const cities = CITIES.map(([name]) => results.find((r) => r.name === name)).filter((r) => chosen.has(r.name));
  fs.mkdirSync(outDir, { recursive: true });
  fs.writeFileSync(candidatesFile, JSON.stringify({ perCity: PER_CITY, cities }, null, 1));
  const total = cities.reduce((sum, c) => sum + Math.min(c.images.length, PER_CITY), 0);
  console.log(`\nChosen: ${cities.map((c) => `${c.name} (${Math.min(c.images.length, PER_CITY)})`).join(', ')}`);
  console.log(`Total ${total} panoramas. Run without --discover to download them.`);
}

// ---- download --------------------------------------------------------------

async function downloadOne(image, file) {
  if (fs.existsSync(file) && fs.statSync(file).size > 100_000) return true;
  const info = await api(`https://graph.mapillary.com/${image.id}?fields=thumb_original_url`);
  if (!info.thumb_original_url) return false;
  for (let attempt = 1; attempt <= 3; attempt++) {
    try {
      const response = await fetch(info.thumb_original_url); // signed CDN link, no token needed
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

async function download() {
  if (!fs.existsSync(candidatesFile)) {
    console.error('Run with --discover first.');
    process.exit(1);
  }
  const { cities, perCity } = JSON.parse(fs.readFileSync(candidatesFile, 'utf8'));
  const rows = [];
  let bytes = 0;
  for (const city of cities) {
    const dir = path.join(outDir, slug(city.name));
    fs.mkdirSync(dir, { recursive: true });
    const done = [];
    const queue = [...city.images];
    await Promise.all(
      Array.from({ length: 6 }, async () => {
        for (let image = queue.shift(); image && done.length < perCity; image = queue.shift()) {
          const file = path.join(dir, `${image.id}.jpg`);
          if ((await downloadOne(image, file)) && done.length < perCity) {
            done.push(image);
            bytes += fs.statSync(file).size;
            process.stdout.write(`\r${city.name}: ${done.length}/${perCity}   `);
          }
        }
      })
    );
    console.log(`\r${city.name}: ${done.length} panoramas          `);
    for (const image of done) {
      rows.push(
        [`m${image.id}`, `${slug(city.name)}/${image.id}.jpg`, image.lat, image.lon, image.heading, city.name, image.captured, image.creator, image.sequence, image.tilt ?? ''].join(',')
      );
    }
  }
  fs.writeFileSync(
    path.join(outDir, 'panos.csv'),
    ['panorama_id,file,lat,lon,heading,place,captured,creator,sequence,tilt', ...rows].join('\n') + '\n'
  );
  console.log(`\n${rows.length} panoramas, ${(bytes / 1e9).toFixed(2)} GB, listed in data/mapillary/panos.csv`);
}

await (process.argv.includes('--discover') ? discover() : download());
