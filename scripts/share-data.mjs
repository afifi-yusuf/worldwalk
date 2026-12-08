// Shares the project's data through a Cloudflare R2 bucket.
//
//   node scripts/share-data.mjs pull              everything the viewer needs: the upright 4096 px
//                                                 panoramas, thumbnails, panos.json, graph.json and the
//                                                 CLIP data. After it, `npm run dev` just works.
//   node scripts/share-data.mjs pull --viewer     just what the viewer shows: graph.json and the
//                                                 panoramas in it, with their thumbnails and depth
//                                                 maps (about a third of the panoramas; the rest
//                                                 only matter for building the graph)
//   node scripts/share-data.mjs pull --originals  the full-size originals of the first 1,200 panoramas
//   node scripts/share-data.mjs push [--originals]  upload (needs `wrangler login` on the account
//                                                 that owns the bucket)
//
// pull needs no account. Both directions are resumable: push remembers what it
// has sent, pull skips files that already exist.
//
// The bucket is on R2's free tier (10 GB). push refuses to take the bucket past
// LIMIT_GB so it can never start costing money. That is why only the first
// 1,200 originals are there: any panorama can be fetched again from Mapillary
// by the id in panos.csv (scripts/download-mapillary.mjs).
//
// Only Mapillary imagery is shared (CC BY-SA). The Metropolis subset is not.

import fs from 'node:fs';
import path from 'node:path';
import { spawn } from 'node:child_process';
import { fileURLToPath } from 'node:url';

const BUCKET = 'worldwalk-data';
// Public address of the bucket, printed by `wrangler r2 bucket dev-url enable`.
const PUBLIC_URL = 'https://pub-e5f32eeee60c4e7991820d414589e272.r2.dev';
const LIMIT_GB = 9;
const PARALLEL = 5;

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const originals = process.argv.includes('--originals');
const viewerOnly = process.argv.includes('--viewer');
const sentFile = path.join(root, 'data', '.r2-sent'); // one "key<TAB>bytes" line per object in the bucket
const TYPES = { '.jpg': 'image/jpeg', '.png': 'image/png', '.json': 'application/json', '.csv': 'text/csv' };
const typeOf = (file) => TYPES[path.extname(file)] ?? 'application/octet-stream';

// The two sets, as [key in the bucket, file on disk]. `list` is the key of the
// set's own list of keys, which pull reads first.
function localSet() {
  if (originals) {
    const dir = path.join(root, 'data', 'mapillary');
    // The bucket's list of originals is a panos.csv holding just those rows.
    const sent = readSent();
    const files = fs.readFileSync(path.join(dir, 'panos.csv'), 'utf8').split(/\r?\n/).slice(1).filter((l) => l.trim()).map((l) => l.split(',')[1]);
    return { list: null, items: files.filter((f) => sent.has(`mapillary/${f}`)).map((f) => [`mapillary/${f}`, path.join(dir, f)]) };
  }
  const pub = path.join(root, 'public');
  const graph = JSON.parse(fs.readFileSync(path.join(pub, 'graph.json'), 'utf8'));
  const panos = JSON.parse(fs.readFileSync(path.join(pub, 'panos.json'), 'utf8')).filter((p) => p.credit !== 'Mapillary Metropolis');
  const items = [
    ['web/graph.json', path.join(pub, 'graph.json')],
    ['web/panos.csv', path.join(root, 'data', 'mapillary', 'panos.csv')],
    ...['ids.json', 'views.f32', 'scores.json'].map((f) => [`web/clip/${f}`, path.join(root, 'data', 'clip', f)]),
    ...['ids.json', 'seams.i8'].map((f) => [`web/dino/${f}`, path.join(root, 'data', 'dino', f)]),
    ...panos.map((p) => [`web/panos/${p.id}.jpg`, path.join(pub, 'panos', `${p.id}.jpg`)]),
    // Thumbnails only matter to the viewer, which only shows panoramas in the graph.
    ...graph.nodes.map((n) => [`web/panos/thumbs/${n.id}.jpg`, path.join(pub, 'panos', 'thumbs', `${n.id}.jpg`)]),
    // Depth maps for the headset (npm run depth), where they have been made.
    ...graph.nodes.map((n) => [`web/panos/depth/${n.id}.png`, path.join(pub, 'panos', 'depth', `${n.id}.png`)]),
  ].filter(([, file]) => fs.existsSync(file));
  // panos.json without the panoramas that are not shared.
  const listed = path.join(root, 'data', '.r2-panos.json');
  fs.writeFileSync(listed, JSON.stringify(panos));
  items.push(['web/panos.json', listed]);
  return { list: 'web/files.txt', items };
}

// Where a pulled key belongs on disk.
function target(key) {
  if (key.startsWith('mapillary/')) return path.join(root, 'data', key);
  if (key.startsWith('web/clip/')) return path.join(root, 'data', 'clip', key.slice('web/clip/'.length));
  if (key.startsWith('web/dino/')) return path.join(root, 'data', 'dino', key.slice('web/dino/'.length));
  if (key === 'web/panos.csv') return path.join(root, 'data', 'mapillary', 'panos.csv');
  return path.join(root, 'public', key.slice('web/'.length));
}

function readSent() {
  const sent = new Map();
  if (fs.existsSync(sentFile)) for (const line of fs.readFileSync(sentFile, 'utf8').split('\n')) if (line) sent.set(line.split('\t')[0], Number(line.split('\t')[1]));
  // Sent by the first version of this script, which kept its own list.
  const old = path.join(root, 'data', 'mapillary', '.uploaded');
  if (fs.existsSync(old)) {
    for (const f of fs.readFileSync(old, 'utf8').split('\n')) {
      const file = path.join(root, 'data', 'mapillary', f);
      if (f && !sent.has(`mapillary/${f}`) && fs.existsSync(file)) sent.set(`mapillary/${f}`, fs.statSync(file).size);
    }
  }
  return sent;
}

async function pool(items, worker) {
  let next = 0, done = 0;
  const failed = [];
  await Promise.all(
    Array.from({ length: PARALLEL }, async () => {
      for (let i = next++; i < items.length; i = next++) {
        try {
          await worker(items[i]);
        } catch (error) {
          failed.push(`${items[i][0] ?? items[i]}: ${error.message}`);
        }
        if (++done % 50 === 0 || done === items.length) console.log(`${done}/${items.length}`);
      }
    })
  );
  return failed;
}

// Cloudflare's API allows about 1,200 requests per five minutes; when it says
// "too many", wait and try again.
async function put(key, file) {
  for (let attempt = 1; ; attempt++) {
    try {
      return await putOnce(key, file);
    } catch (error) {
      if (attempt >= 6 || !/429|Too Many|timed out|ECONNRESET|5\d\d/.test(error.message)) throw error;
      await new Promise((resolve) => setTimeout(resolve, 20_000 * attempt));
    }
  }
}

function putOnce(key, file) {
  return new Promise((resolve, reject) => {
    const child = spawn('npx', ['wrangler', 'r2', 'object', 'put', `${BUCKET}/${key}`, '--file', file, '--content-type', typeOf(key)], {
      cwd: root,
      stdio: ['ignore', 'ignore', 'pipe'],
    });
    let err = '';
    child.stderr.on('data', (d) => (err += d));
    child.on('close', (code) => (code === 0 ? resolve() : reject(new Error(err.trim().slice(-600) || `exit ${code}`))));
  });
}

async function push() {
  const { list, items } = localSet();
  const sent = readSent();
  const size = (file) => fs.statSync(file).size;
  // A file is sent again when its size has changed (a rebuilt thumbnail, a new graph).
  const todo = items.filter(([key, file]) => sent.get(key) !== size(file));
  let total = todo.reduce((sum, [, file]) => sum + size(file), 0);
  const replaced = new Set(todo.map(([key]) => key));
  for (const [key, bytes] of sent) if (!replaced.has(key)) total += bytes;
  if (total / 1e9 > LIMIT_GB)
    throw new Error(`This would put ${(total / 1e9).toFixed(1)} GB in the bucket; the limit is ${LIMIT_GB} GB (free tier is 10).`);

  console.log(`Uploading ${todo.length} files (${items.length - todo.length} already there; ${(total / 1e9).toFixed(1)} GB in the bucket afterwards)`);
  const log = fs.createWriteStream(sentFile, { flags: 'a' });
  const failed = await pool(todo, async ([key, file]) => {
    await put(key, file);
    log.write(`${key}\t${size(file)}\n`);
  });
  await new Promise((resolve) => log.end(resolve));
  if (failed.length) {
    console.error(`${failed.length} failed, run again to retry. First: ${failed[0]}`);
    process.exit(1);
  }
  // The list goes last, so it never names a file that is not there yet.
  if (list) {
    const file = path.join(root, 'data', '.r2-files.txt');
    fs.writeFileSync(file, items.map(([key]) => key).join('\n') + '\n');
    await put(list, file);
  }
  console.log('Done.');
}

async function pull() {
  const get = async (key) => {
    const response = await fetch(`${PUBLIC_URL}/${key}`);
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    return Buffer.from(await response.arrayBuffer());
  };
  let keys;
  if (originals) {
    const csv = (await get('mapillary/panos.csv')).toString('utf8');
    keys = csv.split(/\r?\n/).slice(1).filter((l) => l.trim()).map((l) => `mapillary/${l.split(',')[1]}`);
  } else {
    keys = (await get('web/files.txt')).toString('utf8').split('\n').filter(Boolean);
    if (viewerOnly) {
      const shown = new Set(JSON.parse((await get('web/graph.json')).toString('utf8')).nodes.map((n) => n.id));
      keys = keys.filter((key) => key === 'web/graph.json' || (key.startsWith('web/panos/') && shown.has(path.basename(key).split('.')[0])));
    }
  }
  // Small files (lists, the graph) are always refreshed; images are kept if present.
  const todo = keys.filter((key) => !/\.(jpg|png)$/.test(key) || !fs.existsSync(target(key)));
  console.log(`Downloading ${todo.length} files (${keys.length - todo.length} already here)`);
  const failed = await pool(todo, async (key) => {
    const file = target(key);
    fs.mkdirSync(path.dirname(file), { recursive: true });
    fs.writeFileSync(file + '.part', await get(key));
    fs.renameSync(file + '.part', file);
  });
  if (failed.length) {
    console.error(`${failed.length} failed, run again to retry. First: ${failed[0]}`);
    process.exit(1);
  }
  if (!originals) fs.writeFileSync(path.join(root, 'public', 'panos', '.version'), '2');
  console.log(originals ? 'Done.' : 'Done. Next: npm run dev');
}

const command = { push, pull }[process.argv[2]];
if (!command) {
  console.error('Usage: node scripts/share-data.mjs push|pull [--originals]');
  process.exit(1);
}
command().catch((error) => {
  console.error(error.message);
  process.exit(1);
});
