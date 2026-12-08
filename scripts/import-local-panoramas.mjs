// Imports the city-wide panoramas downloaded by ../worldwalk/get_panos.py into
// an isolated viewer profile. Images are hard-linked, not copied, so the
// experiment consumes no second copy of the source dataset.
//
//   node scripts/import-local-panoramas.mjs
//   node scripts/import-local-panoramas.mjs --source /path/to/mapillary_data
//
// The default destination is profiles/ordinary. Override it with
// WORLDWALK_PROFILE, although "ordinary" is recommended for the experiment.

import fs from 'node:fs';
import path from 'node:path';
import { dataRoot, profile, projectRoot } from './workspace.mjs';

const arg = (name, fallback) => {
  const i = process.argv.indexOf(`--${name}`);
  return i === -1 ? fallback : process.argv[i + 1];
};

if (!profile) {
  console.error('Set WORLDWALK_PROFILE (normally "ordinary") so the main viewer data cannot be overwritten.');
  process.exit(1);
}

const sourceRoot = path.resolve(arg('source', path.join(projectRoot, '..', 'mapillary_data')));
if (!fs.existsSync(sourceRoot)) {
  console.error(`Panorama dataset not found: ${sourceRoot}`);
  process.exit(1);
}

const destination = path.join(dataRoot, 'mapillary');
fs.mkdirSync(destination, { recursive: true });

const title = (slug) => slug
  .split('_')
  .map((part) => part ? part[0].toUpperCase() + part.slice(1) : part)
  .join(' ');
const csv = (value) => {
  const text = String(value ?? '');
  return /[",\r\n]/.test(text) ? `"${text.replaceAll('"', '""')}"` : text;
};
const captureDate = (value) => {
  if (!value) return '';
  const date = new Date(Number(value));
  return Number.isNaN(date.valueOf()) ? '' : date.toISOString().slice(0, 10);
};

const columns = ['panorama_id', 'file', 'lat', 'lon', 'heading', 'place', 'captured', 'creator', 'sequence', 'tilt', 'landmark', 'rx', 'ry', 'rz'];
const rows = [];
const seen = new Set();
let linked = 0, already = 0, skipped = 0;

for (const city of fs.readdirSync(sourceRoot, { withFileTypes: true }).filter((entry) => entry.isDirectory()).sort((a, b) => a.name.localeCompare(b.name))) {
  const metadata = path.join(sourceRoot, city.name, 'metadata', 'panoramas.jsonl');
  if (!fs.existsSync(metadata)) continue;
  const lines = fs.readFileSync(metadata, 'utf8').split(/\r?\n/).filter(Boolean);
  for (const line of lines) {
    let pano;
    try {
      pano = JSON.parse(line);
    } catch {
      skipped++;
      continue;
    }
    if (!pano.id || seen.has(String(pano.id))) {
      skipped++;
      continue;
    }
    const relativeSource = pano.panorama_path ?? `panoramas/${pano.id}/panorama.jpg`;
    const source = path.resolve(sourceRoot, city.name, relativeSource);
    if (!fs.existsSync(source)) {
      skipped++;
      continue;
    }
    const id = `m${pano.id}`;
    const relativeDestination = `${city.name}/${pano.id}.jpg`;
    const target = path.join(destination, ...relativeDestination.split('/'));
    fs.mkdirSync(path.dirname(target), { recursive: true });
    if (!fs.existsSync(target)) {
      try {
        fs.linkSync(source, target);
      } catch (error) {
        throw new Error(`Could not hard-link ${source} to ${target}. Keep the dataset and viewer on the same drive. ${error.message}`);
      }
      linked++;
    } else {
      already++;
    }
    const coordinates = pano.computed_geometry?.coordinates ?? pano.geometry?.coordinates ?? [];
    const lon = pano.longitude ?? coordinates[0];
    const lat = pano.latitude ?? coordinates[1];
    const heading = pano.computed_compass_angle ?? pano.compass_angle ?? 0;
    if (!Number.isFinite(Number(lat)) || !Number.isFinite(Number(lon))) {
      skipped++;
      continue;
    }
    seen.add(String(pano.id));
    rows.push({
      panorama_id: id,
      file: relativeDestination,
      lat,
      lon,
      heading,
      place: title(city.name),
      captured: captureDate(pano.captured_at),
      creator: '',
      sequence: pano.sequence_id ?? '',
      tilt: '', landmark: '', rx: '', ry: '', rz: '',
    });
  }
}

const output = [columns.join(','), ...rows.map((row) => columns.map((column) => csv(row[column])).join(',')), ''].join('\n');
fs.writeFileSync(path.join(destination, 'panos.csv'), output);
console.log(`Imported ${rows.length} panoramas from ${sourceRoot}`);
console.log(`  ${linked} new hard links, ${already} already linked, ${skipped} skipped`);
console.log(`  metadata: ${path.join(destination, 'panos.csv')}`);

