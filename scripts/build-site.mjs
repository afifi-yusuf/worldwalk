// Builds the site for deployment into dist/.
//
// Unlike "vite build", this copies only the panoramas the journey graph uses
// (public/ holds every downloaded panorama, which is far more than a host
// needs), and it never embeds the local Mapbox token: see vite.config.js.

import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const pub = path.join(root, 'public');
const dist = path.join(root, 'dist');

const graph = JSON.parse(fs.readFileSync(path.join(pub, 'graph.json'), 'utf8'));

fs.rmSync(dist, { recursive: true, force: true });
execFileSync('npx', ['vite', 'build'], { cwd: root, stdio: 'inherit', env: { ...process.env, WORLDWALK_DEPLOY: '1' } });

fs.mkdirSync(path.join(dist, 'panos', 'thumbs'), { recursive: true });
fs.mkdirSync(path.join(dist, 'panos', 'depth'), { recursive: true });
fs.copyFileSync(path.join(pub, 'graph.json'), path.join(dist, 'graph.json'));
let bytes = 0;
let depths = 0;
for (const { id } of graph.nodes) {
  // Depth maps (npm run depth) are only there for the panoramas that have been through it.
  const depth = `panos/depth/${id}.png`;
  const hasDepth = fs.existsSync(path.join(pub, depth));
  depths += hasDepth;
  for (const file of [`panos/${id}.jpg`, `panos/thumbs/${id}.jpg`, ...(hasDepth ? [depth] : [])]) {
    fs.copyFileSync(path.join(pub, file), path.join(dist, file));
    bytes += fs.statSync(path.join(dist, file)).size;
  }
}
console.log(`dist/ ready: ${graph.nodes.length} panoramas (${depths} with depth) in ${graph.cities.length} cities, ${(bytes / 1e6).toFixed(0)} MB of images.`);
