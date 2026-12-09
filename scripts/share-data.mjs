// Shares the project's data through a Cloudflare R2 bucket.
//
//   node scripts/share-data.mjs pull              everything the viewer needs: the upright 4096 px
//                                                 panoramas, thumbnails, panos.json, graph.json and the
//                                                 CLIP data. After it, `npm run dev` just works.
//   node scripts/share-data.mjs pull --originals  the full-size originals of the first 1,200 panoramas
//   node scripts/share-data.mjs push --merge --graph graph-r2-diverse-v3.json
//                                                 preserve the existing R2 dataset, upload the
//                                                 selected graph as active + named, and share the
//                                                 CLIP/DINO caches (needs `wrangler login`)
//   node scripts/share-data.mjs push --merge --graph graph-r2-diverse-v3.json --dry-run
//                                                 validate and report without uploading
//   node scripts/share-data.mjs push --originals  upload full-size source images
//
// Upload authentication:
//   - If R2_ENDPOINT (or the legacy ENDPOINT name) is set, upload with the AWS
//     CLI and its AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY environment vars.
//   - Otherwise, use Wrangler and CLOUDFLARE_API_TOKEN as before.
//
// pull needs no account. Both directions are resumable: push remembers what it
// has sent, pull skips files that already exist.
//
// Only Mapillary imagery is shared (CC BY-SA). The Metropolis subset is not.

import fs from 'node:fs';
import path from 'node:path';
import { spawn } from 'node:child_process';
import { fileURLToPath } from 'node:url';

const BUCKET = 'worldwalk-data';
// Public address of the bucket, printed by `wrangler r2 bucket dev-url enable`.
const PUBLIC_URL = 'https://pub-e5f32eeee60c4e7991820d414589e272.r2.dev';
const PARALLEL = 5;

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const originals = process.argv.includes('--originals');
const merge = process.argv.includes('--merge');
const dryRun = process.argv.includes('--dry-run');
const s3Endpoint = process.env.R2_ENDPOINT || process.env.ENDPOINT || '';
const option = (name, fallback) => {
  const at = process.argv.indexOf(`--${name}`);
  if (at < 0) return fallback;
  if (!process.argv[at + 1] || process.argv[at + 1].startsWith('--')) throw new Error(`--${name} needs a value`);
  return process.argv[at + 1];
};
const graphName = option('graph', 'graph.json');
if (path.basename(graphName) !== graphName || !graphName.endsWith('.json'))
  throw new Error('--graph must be a JSON filename inside public/, for example graph-r2-diverse-v3.json');
const sentFile = path.join(root, 'data', '.r2-sent'); // one "key<TAB>bytes" line per object in the bucket
const TYPES = { '.jpg': 'image/jpeg', '.json': 'application/json', '.csv': 'text/csv' };
const typeOf = (file) => TYPES[path.extname(file)] ?? 'application/octet-stream';

// The two sets, as [key in the bucket, file on disk]. `list` is the key of the
// set's own list of keys, which pull reads first.
async function getPublic(key) {
  const response = await fetch(`${PUBLIC_URL}/${key}`);
  if (!response.ok) throw new Error(`Could not read existing R2 ${key}: HTTP ${response.status}`);
  return response;
}

async function remoteState() {
  if (!merge || originals) return { keys: [], panos: [] };
  const [filesResponse, panosResponse] = await Promise.all([
    getPublic('web/files.txt'),
    getPublic('web/panos.json'),
  ]);
  return {
    keys: (await filesResponse.text()).split(/\r?\n/).filter(Boolean),
    panos: JSON.parse(await panosResponse.text()),
  };
}

function validateCache(kind, ids, graphIds) {
  const missing = graphIds.filter((id) => !ids.has(id));
  if (missing.length) throw new Error(`${kind} cache is missing ${missing.length} graph nodes; first: ${missing[0]}`);
}

async function localSet() {
  if (originals) {
    const dir = path.join(root, 'data', 'mapillary');
    // The bucket's list of originals is a panos.csv holding just those rows.
    const sent = readSent();
    const files = fs.readFileSync(path.join(dir, 'panos.csv'), 'utf8').split(/\r?\n/).slice(1).filter((l) => l.trim()).map((l) => l.split(',')[1]);
    return {
      list: null,
      items: files.filter((f) => sent.has(`mapillary/${f}`)).map((f) => [`mapillary/${f}`, path.join(dir, f)]),
      manifestKeys: [],
      remoteKeys: new Set(),
      report: '',
    };
  }
  const pub = path.join(root, 'public');
  const graphFile = path.join(pub, graphName);
  if (!fs.existsSync(graphFile)) throw new Error(`Graph not found: ${graphFile}`);
  const graph = JSON.parse(fs.readFileSync(graphFile, 'utf8'));
  const graphIds = graph.nodes.map((node) => node.id);
  const graphIdSet = new Set(graphIds);
  if (graphIdSet.size !== graphIds.length) throw new Error('Selected graph contains duplicate panorama IDs.');

  const remote = await remoteState();
  const remoteKeys = new Set(remote.keys);
  const localPanos = JSON.parse(fs.readFileSync(path.join(pub, 'panos.json'), 'utf8'))
    .filter((pano) => pano.credit !== 'Mapillary Metropolis');
  const byId = new Map();
  for (const pano of remote.panos) if (pano.credit !== 'Mapillary Metropolis') byId.set(pano.id, pano);
  for (const pano of localPanos) byId.set(pano.id, pano); // fresher local metadata wins
  const panos = [...byId.values()];
  const catalogIds = new Set(panos.map((pano) => pano.id));
  const missingCatalog = graphIds.filter((id) => !catalogIds.has(id));
  if (missingCatalog.length)
    throw new Error(`Merged panos.json is missing ${missingCatalog.length} graph nodes; first: ${missingCatalog[0]}`);

  const clipIds = new Set(JSON.parse(fs.readFileSync(path.join(root, 'data', 'clip', 'ids.json'), 'utf8')));
  const dinoIds = new Set(JSON.parse(fs.readFileSync(path.join(root, 'data', 'dino', 'ids.json'), 'utf8')));
  validateCache('CLIP', clipIds, graphIds);
  validateCache('DINO', dinoIds, graphIds);

  const namedGraphKey = `web/graphs/${graphName}`;
  const rawItems = [
    ['web/graph.json', graphFile],
    [namedGraphKey, graphFile],
    ['web/panos.csv', path.join(root, 'data', 'mapillary', 'panos.csv')],
    ...['ids.json', 'views.f32', 'scores.json'].map((f) => [`web/clip/${f}`, path.join(root, 'data', 'clip', f)]),
    ...['ids.json', 'seams.i8'].map((f) => [`web/dino/${f}`, path.join(root, 'data', 'dino', f)]),
    ...localPanos.map((p) => [`web/panos/${p.id}.jpg`, path.join(pub, 'panos', `${p.id}.jpg`)]),
    // Thumbnails only matter to the viewer, which only shows panoramas in the graph.
    ...graph.nodes.map((n) => [`web/panos/thumbs/${n.id}.jpg`, path.join(pub, 'panos', 'thumbs', `${n.id}.jpg`)]),
  ];
  const unavailable = rawItems.filter(([key, file]) => !fs.existsSync(file) && !remoteKeys.has(key));
  if (unavailable.length)
    throw new Error(`${unavailable.length} required files are neither local nor already in R2; first: ${unavailable[0][0]}`);

  // panos.json contains the union of the existing R2 catalog and local
  // Mapillary data. Metropolis is deliberately excluded by license.
  const listed = path.join(root, 'data', '.r2-panos.json');
  fs.writeFileSync(listed, JSON.stringify(panos));
  rawItems.push(['web/panos.json', listed]);

  // Remote-only panorama files stay in the published manifest. Locally
  // available files are candidates for upload; Map removes duplicate keys.
  const items = [...new Map(rawItems.filter(([, file]) => fs.existsSync(file))).entries()];
  const manifestKeys = [...new Set([...remote.keys, ...rawItems.map(([key]) => key)])].sort();
  const remotePanos = remote.panos.length;
  const addedPanos = panos.length - remotePanos;
  const report =
    `Graph: ${graphName} (${graph.nodes.length} nodes)\n` +
    `Catalog: ${panos.length} Mapillary panoramas (${remotePanos} existing R2, ${addedPanos} added after ID merge)\n` +
    `Embeddings: ${clipIds.size} CLIP IDs, ${dinoIds.size} DINO IDs\n` +
    `Manifest: ${manifestKeys.length} keys (${remote.keys.length} currently published)`;
  return { list: 'web/files.txt', items, manifestKeys, remoteKeys, report };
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
      if (attempt >= 6 || !/429|Too Many|timed out|ECONNRESET|5\d\d|SlowDown|RequestTimeout/i.test(error.message)) throw error;
      await new Promise((resolve) => setTimeout(resolve, 20_000 * attempt));
    }
  }
}

function putOnce(key, file) {
  return new Promise((resolve, reject) => {
    const command = s3Endpoint ? 'aws' : 'npx';
    const args = s3Endpoint
      ? [
          's3', 'cp', file, `s3://${BUCKET}/${key}`,
          '--endpoint-url', s3Endpoint,
          '--content-type', typeOf(key),
          '--only-show-errors',
        ]
      : ['wrangler', 'r2', 'object', 'put', `${BUCKET}/${key}`, '--file', file, '--content-type', typeOf(key)];
    const child = spawn(command, args, {
      cwd: root,
      stdio: ['ignore', 'ignore', 'pipe'],
    });
    let err = '';
    child.stderr.on('data', (d) => (err += d));
    child.on('close', (code) => (code === 0 ? resolve() : reject(new Error(err.trim().slice(-600) || `exit ${code}`))));
  });
}

async function push() {
  const { list, items, manifestKeys, remoteKeys, report } = await localSet();
  const sent = readSent();
  const size = (file) => fs.statSync(file).size;
  // Panorama JPEG keys are immutable by image ID, so an object already named
  // by the live manifest does not need to be resent when the local upload log
  // is unavailable. The local size log still takes precedence so an
  // interrupted publication resumes instead of retransmitting completed
  // objects; metadata is resent whenever its recorded size changes.
  const todo = items.filter(([key, file]) => {
    if (sent.get(key) === size(file)) return false;
    if (merge && key.endsWith('.jpg') && remoteKeys.has(key)) return false;
    return true;
  });
  const uploadBytes = todo.reduce((sum, [, file]) => sum + size(file), 0);
  if (report) console.log(report);
  console.log(`Uploader: ${s3Endpoint ? `AWS CLI (${s3Endpoint})` : 'Wrangler'}`);
  console.log(
    `${dryRun ? 'Would upload' : 'Uploading'} ${todo.length} files ` +
    `(${items.length - todo.length} retained; ${(uploadBytes / 1e9).toFixed(2)} GB transferred)`
  );
  if (dryRun) {
    console.log('Dry run complete. No R2 objects were changed.');
    return;
  }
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
    fs.writeFileSync(file, manifestKeys.join('\n') + '\n');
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
  }
  // Small files (lists, the graph) are always refreshed; images are kept if present.
  const todo = keys.filter((key) => !key.endsWith('.jpg') || !fs.existsSync(target(key)));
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
