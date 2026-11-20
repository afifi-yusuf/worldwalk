// Builds web-sized copies of the panoramas for the viewer.
//
//   <source>.jpg (any equirectangular size)
//     -> public/panos/<id>.jpg         (4096x2048, what the viewer textures)
//     -> public/panos/thumbs/<id>.jpg  (crop around the image centre, for the ribbon)
//     -> public/panos.json             (ordered list, with position, place and credit if known)
//
// Sources, each used if present:
//   data/panorama_subset/   the Metropolis subset: manifest.csv, plus an
//                           optional positions.csv with the columns
//                           panorama_id,lat,lon[,heading][,place]
//   data/mapillary/         panos.csv written by scripts/download-mapillary.mjs
//
// If no panorama at all has a real position, every one gets a made-up position
// spread over a few world cities (marked placeholder: true) so the globe can
// be tested. Once any real positions exist, panoramas without one are simply
// left off the globe.

import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import sharp from 'sharp';
import { placeholderPosition } from './placeholders.mjs';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const out = path.join(root, 'public', 'panos');
const PANO_WIDTH = 4096;

function readCsv(file) {
  const text = fs.readFileSync(file, 'utf8').replace(/^﻿/, '');
  const [header, ...lines] = text.split(/\r?\n/).filter((l) => l.trim());
  const cols = header.split(',').map((c) => c.replace(/"/g, '').trim());
  return lines.map((line) => {
    const cells = line.split(',').map((c) => c.replace(/"/g, '').trim());
    return Object.fromEntries(cols.map((c, i) => [c, cells[i]]));
  });
}

const sources = []; // { entry, input }

const metropolis = path.join(root, 'data', 'panorama_subset');
if (fs.existsSync(path.join(metropolis, 'manifest.csv'))) {
  const positions = new Map();
  const positionsFile = path.join(metropolis, 'positions.csv');
  if (fs.existsSync(positionsFile)) for (const row of readCsv(positionsFile)) positions.set(row.panorama_id, row);
  for (const row of readCsv(path.join(metropolis, 'manifest.csv'))) {
    const entry = { id: row.panorama_id, credit: 'Mapillary Metropolis' };
    const pos = positions.get(entry.id);
    if (pos?.lat && pos?.lon) {
      entry.lat = Number(pos.lat);
      entry.lon = Number(pos.lon);
      if (pos.heading) entry.heading = Number(pos.heading);
      if (pos.place) entry.place = pos.place;
    }
    sources.push({ entry, input: path.join(metropolis, row.CAM_EQUIRECTANGULAR) });
  }
}

const mapillary = path.join(root, 'data', 'mapillary');
if (fs.existsSync(path.join(mapillary, 'panos.csv'))) {
  for (const row of readCsv(path.join(mapillary, 'panos.csv'))) {
    const input = path.join(mapillary, row.file);
    if (!fs.existsSync(input)) continue;
    sources.push({
      input,
      entry: {
        id: row.panorama_id,
        lat: Number(row.lat),
        lon: Number(row.lon),
        heading: Number(row.heading),
        place: row.place,
        credit: `${row.creator || 'contributor'} / Mapillary, CC BY-SA`,
        ...(row.tilt ? { tilt: Number(row.tilt) } : {}),
      },
    });
  }
}

if (!sources.length) {
  console.error('No panoramas found under data/. See the README for where the datasets go.');
  process.exit(1);
}

if (!sources.some(({ entry }) => entry.lat !== undefined)) {
  sources.forEach(({ entry }, i) => Object.assign(entry, placeholderPosition(i, sources.length)));
}

fs.mkdirSync(path.join(out, 'thumbs'), { recursive: true });

let built = 0, done = 0, next = 0;
const failed = new Set();
await Promise.all(
  Array.from({ length: 6 }, async () => {
    for (let i = next++; i < sources.length; i = next++) {
      const { entry, input } = sources[i];
      const pano = path.join(out, `${entry.id}.jpg`);
      const thumb = path.join(out, 'thumbs', `${entry.id}.jpg`);
      try {
        if (!fs.existsSync(pano)) {
          await sharp(input).resize(PANO_WIDTH, PANO_WIDTH / 2, { fit: 'fill' }).jpeg({ quality: 85 }).toFile(pano);
          built++;
        }
        if (!fs.existsSync(thumb)) {
          await sharp(pano)
            .extract({ left: Math.round(PANO_WIDTH * 0.375), top: Math.round(PANO_WIDTH * 0.15), width: Math.round(PANO_WIDTH * 0.25), height: Math.round(PANO_WIDTH * 0.14) })
            .resize(240, 134)
            .jpeg({ quality: 75 })
            .toFile(thumb);
        }
      } catch (error) {
        failed.add(entry.id);
        console.error(`\nSkipping ${entry.id}: ${error.message}`);
      }
      process.stdout.write(`\r${++done}/${sources.length}`);
    }
  })
);

const panos = sources.map(({ entry }) => entry).filter((entry) => !failed.has(entry.id));
fs.writeFileSync(path.join(root, 'public', 'panos.json'), JSON.stringify(panos, null, 1));
const real = panos.filter((p) => p.lat !== undefined && !p.placeholder).length;
console.log(
  `\n${panos.length} panoramas (${built} newly resized), ${real} with real positions` +
    (panos.some((p) => p.placeholder) ? '; the rest have PLACEHOLDER positions.' : '.')
);
