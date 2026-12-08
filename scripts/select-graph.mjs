import fs from 'node:fs';
import path from 'node:path';
import { profile, publicRoot } from './workspace.mjs';

if (!profile) {
  console.error('Set WORLDWALK_PROFILE so the main viewer graph cannot be overwritten.');
  process.exit(1);
}

const selection = process.argv[2];
if (!['ordinary', 'appeal'].includes(selection)) {
  console.error('Usage: node scripts/select-graph.mjs ordinary|appeal');
  process.exit(1);
}
const source = path.join(publicRoot, `graph-${selection}.json`);
if (!fs.existsSync(source)) {
  console.error(`${source} does not exist. Build that graph first.`);
  process.exit(1);
}
fs.copyFileSync(source, path.join(publicRoot, 'graph.json'));
console.log(`Viewer now uses graph-${selection}.json`);

