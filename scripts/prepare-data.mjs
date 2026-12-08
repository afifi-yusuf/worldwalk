// Builds web-sized, upright copies of the panoramas for the viewer.
//
//   <source>.jpg (any equirectangular size)
//     -> public/panos/<id>.jpg         (4096x2048, what the viewer textures)
//     -> public/panos/thumbs/<id>.jpg  (a view around the image centre; scripts/embed.mjs
//                                       later replaces it with the panorama's best view)
//     -> public/panos.json             (list, with position, place, landmark and credit if known)
//
// Sources, each used if present:
//   data/panorama_subset/   the Metropolis subset: manifest.csv, plus an
//                           optional positions.csv with the columns
//                           panorama_id,lat,lon[,heading][,place]
//   data/mapillary/         panos.csv written by scripts/download-mapillary.mjs
//
// Levelling: a camera on a helmet or a bike is rarely upright, which bends the
// horizon into a wave. Where Mapillary has reconstructed the camera's rotation
// the panorama is re-projected so that up is up. Panoramas tilted more than
// MAX_TILT are skipped: once levelled, the rig below the camera would rise far
// into the picture on one side.
//
// If no panorama at all has a real position, every one gets a made-up position
// spread over a few world cities (marked placeholder: true) so the globe can
// be tested. Once any real positions exist, panoramas without one are simply
// left off the globe.

import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { Worker, isMainThread, parentPort, workerData } from 'node:worker_threads';
import sharp from 'sharp';
import { workspaceRoot } from './workspace.mjs';

const root = workspaceRoot;
const out = path.join(root, 'public', 'panos');
const W = Number(process.env.PANORAMA_WIDTH ?? 4096);
if (!Number.isInteger(W) || W < 1024 || W % 2) throw new Error('PANORAMA_WIDTH must be an even integer of at least 1024.');
const H = W / 2;
const MAX_TILT = 25;
const VERSION = `2:${W}`; // format version plus output resolution

// ---- worker: one panorama at a time ------------------------------------------

// Rotation matrix (row-major) from Mapillary's angle-axis vector. It takes
// world directions (east, north, up) to camera directions (right, down, forward).
function rotationMatrix([x, y, z]) {
  const angle = Math.hypot(x, y, z);
  if (angle < 1e-9) return [1, 0, 0, 0, 1, 0, 0, 0, 1];
  const [kx, ky, kz] = [x / angle, y / angle, z / angle];
  const c = Math.cos(angle), s = Math.sin(angle), t = 1 - c;
  return [
    c + kx * kx * t, kx * ky * t - kz * s, kx * kz * t + ky * s,
    ky * kx * t + kz * s, c + ky * ky * t, ky * kz * t - kx * s,
    kz * kx * t - ky * s, kz * ky * t + kx * s, c + kz * kz * t,
  ];
}

// Re-projects `src` (W x H RGB) so that true up is at the top. The centre of
// the picture keeps its compass heading.
function level(src, rotation) {
  const R = rotationMatrix(rotation);
  const up = [R[2], R[5], R[8]]; // world up, seen from the camera
  // Forward: the camera's forward axis flattened onto the horizontal plane.
  let f = [-up[2] * up[0], -up[2] * up[1], 1 - up[2] * up[2]];
  const fl = Math.hypot(...f);
  f = f.map((v) => v / fl);
  // Right = down x forward, with down = -up.
  const r = [-(up[1] * f[2] - up[2] * f[1]), -(up[2] * f[0] - up[0] * f[2]), -(up[0] * f[1] - up[1] * f[0])];

  const dst = Buffer.allocUnsafe(W * H * 3);
  const colX = new Float32Array(W), colY = new Float32Array(W), colZ = new Float32Array(W);
  for (let x = 0; x < W; x++) {
    const lon = ((x + 0.5) / W - 0.5) * 2 * Math.PI;
    const sin = Math.sin(lon), cos = Math.cos(lon);
    colX[x] = sin * r[0] + cos * f[0];
    colY[x] = sin * r[1] + cos * f[1];
    colZ[x] = sin * r[2] + cos * f[2];
  }
  for (let y = 0; y < H; y++) {
    const lat = (0.5 - (y + 0.5) / H) * Math.PI;
    const cl = Math.cos(lat), sl = Math.sin(lat);
    for (let x = 0; x < W; x++) {
      const vx = cl * colX[x] + sl * up[0];
      const vy = cl * colY[x] + sl * up[1];
      const vz = cl * colZ[x] + sl * up[2];
      // Camera direction -> source pixel. The camera's y axis points down.
      let sx = (Math.atan2(vx, vz) / (2 * Math.PI) + 0.5) * W - 0.5;
      let sy = (0.5 + Math.asin(Math.max(-1, Math.min(1, vy))) / Math.PI) * H - 0.5;
      if (sy < 0) sy = 0;
      if (sy > H - 1) sy = H - 1;
      const x0 = Math.floor(sx), y0 = Math.floor(sy);
      const ax = sx - x0, ay = sy - y0;
      const xa = ((x0 % W) + W) % W, xb = (xa + 1) % W;
      const ya = y0, yb = Math.min(y0 + 1, H - 1);
      const i00 = (ya * W + xa) * 3, i01 = (ya * W + xb) * 3, i10 = (yb * W + xa) * 3, i11 = (yb * W + xb) * 3;
      const o = (y * W + x) * 3;
      for (let c = 0; c < 3; c++) {
        const top = src[i00 + c] + (src[i01 + c] - src[i00 + c]) * ax;
        const bottom = src[i10 + c] + (src[i11 + c] - src[i10 + c]) * ax;
        dst[o + c] = top + (bottom - top) * ay + 0.5;
      }
    }
  }
  return dst;
}

if (!isMainThread) {
  sharp.concurrency(1);
  parentPort.on('message', async ({ id, input, rotation }) => {
    const pano = path.join(out, `${id}.jpg`);
    const thumb = path.join(out, 'thumbs', `${id}.jpg`);
    try {
      let built = false;
      if (!fs.existsSync(pano)) {
        let pixels = await sharp(input).resize(W, H, { fit: 'fill' }).removeAlpha().raw().toBuffer();
        if (rotation) pixels = level(pixels, rotation);
        await sharp(pixels, { raw: { width: W, height: H, channels: 3 } }).jpeg({ quality: 85 }).toFile(pano + '.part');
        fs.renameSync(pano + '.part', pano);
        built = true;
      }
      if (built || !fs.existsSync(thumb)) {
        await sharp(pano)
          .extract({ left: Math.round(W * 0.375), top: Math.round(W * 0.15), width: Math.round(W * 0.25), height: Math.round(W * 0.14) })
          .resize(320, 180)
          .jpeg({ quality: 78 })
          .toFile(thumb);
      }
      parentPort.postMessage({ id, built });
    } catch (error) {
      parentPort.postMessage({ id, error: error.message });
    }
  });
}

// ---- main ----------------------------------------------------------------------

if (isMainThread) {
  const { placeholderPosition } = await import('./placeholders.mjs');
  const { LANDMARKS } = await import('./landmarks.mjs');

  function readCsv(file) {
    const text = fs.readFileSync(file, 'utf8').replace(/^﻿/, '');
    const [header, ...lines] = text.split(/\r?\n/).filter((l) => l.trim());
    const cols = header.split(',').map((c) => c.replace(/"/g, '').trim());
    return lines.map((line) => {
      const cells = line.split(',').map((c) => c.replace(/"/g, '').trim());
      return Object.fromEntries(cols.map((c, i) => [c, cells[i]]));
    });
  }

  const RAD = Math.PI / 180;
  // Compass bearing and distance in metres from one point to another.
  function towards(lat, lon, toLat, toLon) {
    const dLon = (toLon - lon) * RAD;
    const y = Math.sin(dLon) * Math.cos(toLat * RAD);
    const x = Math.cos(lat * RAD) * Math.sin(toLat * RAD) - Math.sin(lat * RAD) * Math.cos(toLat * RAD) * Math.cos(dLon);
    const h = Math.sin(((toLat - lat) * RAD) / 2) ** 2 + Math.cos(lat * RAD) * Math.cos(toLat * RAD) * Math.sin(dLon / 2) ** 2;
    return { bearing: (Math.atan2(y, x) / RAD + 360) % 360, metres: 2 * 6371000 * Math.asin(Math.sqrt(h)) };
  }

  const sources = []; // { entry, input, rotation }
  let tooTilted = 0;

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
    const landmarkAt = new Map(LANDMARKS.map(([city, name, lat, lon]) => [`${city}|${name}`, { lat, lon }]));
    for (const row of readCsv(path.join(mapillary, 'panos.csv'))) {
      const input = path.join(mapillary, row.file);
      if (!fs.existsSync(input)) continue;
      const rotation = row.rx ? [Number(row.rx), Number(row.ry), Number(row.rz)] : null;
      // Degrees between the camera's up and true up. The csv's own tilt column
      // is only used when there is no rotation to work it out from.
      const tilt = rotation
        ? Number(((Math.acos(Math.max(-1, Math.min(1, -rotationMatrix(rotation)[5]))) * 180) / Math.PI).toFixed(1))
        : row.tilt ? Number(row.tilt) : undefined;
      if (tilt > MAX_TILT) {
        tooTilted++;
        continue;
      }
      const entry = {
        id: row.panorama_id,
        lat: Number(row.lat),
        lon: Number(row.lon),
        heading: Number(row.heading),
        place: row.place,
        credit: `${row.creator || 'contributor'} / Mapillary, CC BY-SA`,
        captured: row.captured,
        // Tilt before levelling. Without a rotation the picture is as it came.
        ...(tilt !== undefined ? { tilt } : {}),
        ...(rotation ? { levelled: true } : {}),
      };
      const landmark = landmarkAt.get(`${row.place}|${row.landmark}`);
      if (landmark) {
        const { bearing, metres } = towards(entry.lat, entry.lon, landmark.lat, landmark.lon);
        Object.assign(entry, { landmark: row.landmark, landmarkBearing: Math.round(bearing), landmarkMetres: Math.round(metres) });
      }
      sources.push({ entry, input, rotation: rotation && tilt > 0.5 ? rotation : null });
    }
  }

  if (!sources.length) {
    console.error('No panoramas found under data/. See the README for where the datasets go.');
    process.exit(1);
  }

  if (!sources.some(({ entry }) => entry.lat !== undefined)) {
    sources.forEach(({ entry }, i) => Object.assign(entry, placeholderPosition(i, sources.length)));
  }

  // Copies made by an older version of this script are thrown away.
  const versionFile = path.join(out, '.version');
  if (fs.existsSync(out) && (!fs.existsSync(versionFile) || fs.readFileSync(versionFile, 'utf8') !== VERSION)) {
    console.log('Rebuilding every copy (the format changed)…');
    fs.rmSync(out, { recursive: true });
  }
  fs.mkdirSync(path.join(out, 'thumbs'), { recursive: true });
  fs.writeFileSync(versionFile, VERSION);

  let built = 0, done = 0, next = 0;
  const failed = new Set();
  const threads = Math.max(1, Math.min(os.availableParallelism() - 2, 12));
  await Promise.all(
    Array.from({ length: threads }, () =>
      new Promise((resolve, reject) => {
        const worker = new Worker(fileURLToPath(import.meta.url));
        const give = () => {
          if (next >= sources.length) return worker.terminate().then(resolve);
          const { entry, input, rotation } = sources[next++];
          worker.postMessage({ id: entry.id, input, rotation });
        };
        worker.on('message', (result) => {
          if (result.error) {
            failed.add(result.id);
            console.error(`\nSkipping ${result.id}: ${result.error}`);
          } else if (result.built) built++;
          if (++done % 20 === 0 || done === sources.length) process.stdout.write(`\r${done}/${sources.length}`);
          give();
        });
        worker.on('error', reject);
        give();
      })
    )
  );

  const panos = sources.map(({ entry }) => entry).filter((entry) => !failed.has(entry.id));
  fs.writeFileSync(path.join(root, 'public', 'panos.json'), JSON.stringify(panos, null, 1));
  const real = panos.filter((p) => p.lat !== undefined && !p.placeholder).length;
  console.log(
    `\n${panos.length} panoramas (${built} newly built), ${real} with real positions` +
      (panos.some((p) => p.placeholder) ? '; the rest have PLACEHOLDER positions.' : '.') +
      (tooTilted ? ` Skipped ${tooTilted} tilted more than ${MAX_TILT} degrees.` : '')
  );
}
