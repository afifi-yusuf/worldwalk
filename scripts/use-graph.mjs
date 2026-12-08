// Activates a named graph without rebuilding it.
//
//   npm run use-graph -- graph-r2-diverse.json

import fs from 'node:fs';
import path from 'node:path';
import { publicRoot } from './workspace.mjs';

const name = process.argv[2];
if (!name || !/^graph(?:-[a-zA-Z0-9_-]+)?\.json$/.test(name)) {
  console.error('Usage: npm run use-graph -- graph-name.json');
  process.exit(1);
}
const source = path.join(publicRoot, name);
if (!fs.existsSync(source)) {
  console.error(`${source} does not exist. Build or download it first.`);
  process.exit(1);
}
fs.copyFileSync(source, path.join(publicRoot, 'graph.json'));
console.log(`Viewer now uses ${name}`);

