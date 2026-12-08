// Looks at every panorama with two pretrained models, so the graph builder
// knows what each direction shows, not just its pixels.
//
// Each panorama is cut into VIEWS ordinary perspective views, one every 30
// degrees.
//
// CLIP (image and text) gives each view:
//   - an embedding: two views with similar embeddings show the same kind of
//     scene;
//   - an appeal score: how much more the view resembles the GOOD phrases
//     below than the BAD ones. That is what keeps landmarks and handsome
//     streets in and car roofs, walls and motorways out.
//
// DINOv2 (image only, strong on structure and layout) gives each possible
// seam heading a descriptor: the mean of the model's patch features inside the
// strip a seam there would cover. Two strips with similar descriptors hold the
// same kind of structure at the same place, which is what a seam needs.
//
//   data/clip/ids.json, views.f32   CLIP embeddings, [panorama][view][512]
//   data/clip/scores.json           per panorama: appeal of each view, best view
//   data/dino/ids.json, seams.i8    DINOv2 strip descriptors, [panorama][slot][384], scaled to -127..127
//   public/panos/thumbs/<id>.jpg    replaced by the best view
//
// Runs on the CPU; the models (about 350 MB and 90 MB) are fetched from
// Hugging Face the first time. Embeddings are kept, so a rerun only does new
// panoramas, and changing the phrases only costs a second or two.

import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import sharp from 'sharp';
import { AutoModel, AutoTokenizer, CLIPTextModelWithProjection, CLIPVisionModelWithProjection, Tensor } from '@huggingface/transformers';
import { workspaceRoot } from './workspace.mjs';

export const VIEWS = 12;
export const DIM = 512;
const MODEL = 'Xenova/clip-vit-base-patch32';
const DINO_MODEL = 'Xenova/dinov2-small';
export const DINO_DIM = 384;
export const DINO_SLOTS = 45; // one seam heading every 8 degrees
const DINO_GRID = 16; // patches per side at 224 pixels
const STRIP_HALF = 12; // degrees either side of the seam, as in build-graph
const DINO_ROWS = [2, 12]; // patch rows used: about 30 degrees up to 20 down
const SIZE = 224;
const VIEW_FOV = 80; // degrees, horizontal and vertical
const SRC_W = 1536, SRC_H = 768;
const BATCH_PANOS = 4;

// Technical usability is deliberately separate from scenic appeal. Ordinary
// roads, motorways, vegetation and alleys are not quality failures: they can
// make excellent transitions. The quality score only asks whether a view is
// clear and usable.
const QUALITY_GOOD = [
  'a clear sharp street-level photograph',
  'a well-exposed outdoor street scene in daylight',
  'an unobstructed open view of a road and its surroundings',
  'a street scene with a visible road, buildings and horizon',
  'an ordinary residential street photographed clearly',
  'an urban road with clear perspective lines',
];
const QUALITY_BAD = [
  'a blurry or badly out-of-focus photograph',
  'the roof of a car blocking the photograph',
  'the inside of a vehicle',
  'a bicycle helmet blocking the photograph',
  'a blank wall filling most of the photograph',
  'a dark tunnel',
  'a very dark photograph at night',
  'an indoor room',
  'an extremely overexposed photograph',
  'a close-up pole or pillar blocking the view',
  'a large object immediately in front of the camera',
  'construction barriers or scaffolding blocking the view',
  'a broken or heavily masked panorama',
];

const SCENIC = [
  'a famous landmark',
  'a monument',
  'a grand historic building',
  'a cathedral or temple',
  'a beautiful old town street',
  'a charming street with shops and cafes',
  'a lively city square with people',
  'a scenic waterfront promenade',
  'a city skyline',
  'a famous bridge',
  'a colourful street',
  'a neon-lit city street',
  'a palace with gardens',
];
const ORDINARY = [
  'an ordinary urban road',
  'a residential street',
  'a suburban street',
  'a normal commercial street',
  'a street in an office district',
  'a car park',
  'a motorway with traffic',
  'an empty road in the countryside',
  'a tree-lined road',
  'a narrow city street',
];

const root = workspaceRoot;
const dir = path.join(root, 'data', 'clip');
const idsFile = path.join(dir, 'ids.json');
const viewsFile = path.join(dir, 'views.f32');
const scoresFile = path.join(dir, 'scores.json');

// Centre of view v, in degrees from the centre of the panorama image.
export const viewHeading = (v) => v * (360 / VIEWS) - 180;

// Samples a perspective view out of an equirectangular RGB buffer.
function renderView(src, lonDeg, fovDeg, width, height, out, write) {
  const tan = Math.tan((fovDeg * Math.PI) / 360);
  const lon0 = (lonDeg * Math.PI) / 180;
  const sin0 = Math.sin(lon0), cos0 = Math.cos(lon0);
  for (let y = 0; y < height; y++) {
    const py = (1 - (2 * (y + 0.5)) / height) * tan * (height / width);
    for (let x = 0; x < width; x++) {
      const px = ((2 * (x + 0.5)) / width - 1) * tan;
      // Ray (px, py, 1) turned about the vertical axis by lon0.
      const dx = px * cos0 + sin0, dz = cos0 - px * sin0;
      const lon = Math.atan2(dx, dz);
      const lat = Math.atan2(py, Math.hypot(dx, dz));
      const sx = (((lon / (2 * Math.PI) + 0.5) * SRC_W) % SRC_W + SRC_W) % SRC_W;
      const sy = Math.min(SRC_H - 1, Math.max(0, (0.5 - lat / Math.PI) * SRC_H));
      const i = ((sy | 0) * SRC_W + (sx | 0)) * 3;
      write(out, x, y, src[i], src[i + 1], src[i + 2]);
    }
  }
}

const MEAN = [0.48145466, 0.4578275, 0.40821073];
const STD = [0.26862954, 0.26130258, 0.27577711];
const DINO_MEAN = [0.485, 0.456, 0.406];
const DINO_STD = [0.229, 0.224, 0.225];

const source = (root, id) => sharp(path.join(root, 'public', 'panos', `${id}.jpg`)).resize(SRC_W, SRC_H, { fit: 'fill' }).removeAlpha().raw().toBuffer();
// Writes one pixel of a view into a [3, SIZE, SIZE] slice of a batch tensor.
const tensorWriter = (offset, mean, std) => (out, x, y, r, g, b) => {
  const plane = SIZE * SIZE;
  const i = y * SIZE + x;
  out[offset + i] = (r / 255 - mean[0]) / std[0];
  out[offset + plane + i] = (g / 255 - mean[1]) / std[1];
  out[offset + 2 * plane + i] = (b / 255 - mean[2]) / std[2];
};

async function main() {
  const panos = JSON.parse(fs.readFileSync(path.join(root, 'public', 'panos.json'), 'utf8'));
  fs.mkdirSync(dir, { recursive: true });

  // ---- image embeddings (kept between runs) ----
  const stride = VIEWS * DIM;
  const known = new Map(); // id -> Float32Array(stride)
  if (fs.existsSync(idsFile) && fs.existsSync(viewsFile)) {
    const ids = JSON.parse(fs.readFileSync(idsFile, 'utf8'));
    const bytes = fs.readFileSync(viewsFile);
    const all = new Float32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4);
    ids.forEach((id, i) => known.set(id, all.slice(i * stride, (i + 1) * stride)));
  }
  const save = () => {
    const ids = [...known.keys()];
    const all = new Float32Array(ids.length * stride);
    ids.forEach((id, i) => all.set(known.get(id), i * stride));
    fs.writeFileSync(viewsFile + '.part', Buffer.from(all.buffer));
    fs.renameSync(viewsFile + '.part', viewsFile);
    fs.writeFileSync(idsFile, JSON.stringify(ids));
  };

  const todo = panos.filter((p) => !known.has(p.id) && fs.existsSync(path.join(root, 'public', 'panos', `${p.id}.jpg`)));
  console.log(`${panos.length} panoramas, ${todo.length} to embed`);
  if (todo.length) {
    const vision = await CLIPVisionModelWithProjection.from_pretrained(MODEL, { dtype: 'fp32' });
    const started = Date.now();
    const plane = SIZE * SIZE;
    const writeTensor = (offset) => (out, x, y, r, g, b) => {
      const i = y * SIZE + x;
      out[offset + i] = (r / 255 - MEAN[0]) / STD[0];
      out[offset + plane + i] = (g / 255 - MEAN[1]) / STD[1];
      out[offset + 2 * plane + i] = (b / 255 - MEAN[2]) / STD[2];
    };
    for (let at = 0; at < todo.length; at += BATCH_PANOS) {
      const batch = todo.slice(at, at + BATCH_PANOS);
      const sources = await Promise.all(
        batch.map((p) => sharp(path.join(root, 'public', 'panos', `${p.id}.jpg`)).resize(SRC_W, SRC_H, { fit: 'fill' }).removeAlpha().raw().toBuffer())
      );
      const pixels = new Float32Array(batch.length * VIEWS * 3 * plane);
      sources.forEach((src, b) => {
        for (let v = 0; v < VIEWS; v++) renderView(src, viewHeading(v), VIEW_FOV, SIZE, SIZE, pixels, writeTensor((b * VIEWS + v) * 3 * plane));
      });
      const { image_embeds } = await vision({ pixel_values: new Tensor('float32', pixels, [batch.length * VIEWS, 3, SIZE, SIZE]) });
      const data = image_embeds.data;
      batch.forEach((p, b) => {
        const mine = new Float32Array(stride);
        for (let v = 0; v < VIEWS; v++) {
          const from = (b * VIEWS + v) * DIM;
          let norm = 0;
          for (let d = 0; d < DIM; d++) norm += data[from + d] ** 2;
          norm = Math.sqrt(norm);
          for (let d = 0; d < DIM; d++) mine[v * DIM + d] = data[from + d] / norm;
        }
        known.set(p.id, mine);
      });
      const done = Math.min(at + BATCH_PANOS, todo.length);
      if (done % 100 < BATCH_PANOS || done === todo.length) {
        const rate = done / ((Date.now() - started) / 1000);
        console.log(`  ${done}/${todo.length}  (${rate.toFixed(1)} panoramas/s)`);
      }
      if (done % 400 < BATCH_PANOS) save();
    }
    save();
  }

  // ---- DINOv2 strip descriptors (kept between runs) ----
  {
    const dinoDir = path.join(root, 'data', 'dino');
    fs.mkdirSync(dinoDir, { recursive: true });
    const dinoIds = path.join(dinoDir, 'ids.json');
    const dinoFile = path.join(dinoDir, 'seams.i8');
    const each = DINO_SLOTS * DINO_DIM;
    const have = new Map(); // id -> Int8Array(each)
    if (fs.existsSync(dinoIds) && fs.existsSync(dinoFile)) {
      const ids = JSON.parse(fs.readFileSync(dinoIds, 'utf8'));
      const bytes = fs.readFileSync(dinoFile);
      const all = new Int8Array(bytes.buffer, bytes.byteOffset, bytes.byteLength);
      ids.forEach((id, i) => have.set(id, all.slice(i * each, (i + 1) * each)));
    }
    const saveDino = () => {
      const ids = [...have.keys()];
      const all = new Int8Array(ids.length * each);
      ids.forEach((id, i) => all.set(have.get(id), i * each));
      fs.writeFileSync(dinoFile + '.part', Buffer.from(all.buffer));
      fs.renameSync(dinoFile + '.part', dinoFile);
      fs.writeFileSync(dinoIds, JSON.stringify(ids));
    };

    // For every seam slot: which view it falls in, and which patch columns of
    // that view lie inside the strip around it.
    const slots = Array.from({ length: DINO_SLOTS }, (_, slot) => {
      const heading = slot * (360 / DINO_SLOTS) - 180;
      const view = Math.round((heading + 180) / (360 / VIEWS)) % VIEWS;
      const offset = ((heading - viewHeading(view) + 540) % 360) - 180;
      const columns = [];
      for (let c = 0; c < DINO_GRID; c++) {
        const angle = (Math.atan((((c + 0.5) / DINO_GRID) * 2 - 1) * Math.tan((VIEW_FOV * Math.PI) / 360)) * 180) / Math.PI;
        if (Math.abs(angle - offset) <= STRIP_HALF) columns.push(c);
      }
      return { view, columns };
    });

    const dinoTodo = panos.filter((p) => !have.has(p.id) && fs.existsSync(path.join(root, 'public', 'panos', `${p.id}.jpg`)));
    console.log(`DINOv2: ${dinoTodo.length} to embed`);
    if (dinoTodo.length) {
      const dino = await AutoModel.from_pretrained(DINO_MODEL, { dtype: 'fp32' });
      const started = Date.now();
      const plane = SIZE * SIZE;
      const tokens = 1 + DINO_GRID * DINO_GRID;
      for (let at = 0; at < dinoTodo.length; at += BATCH_PANOS) {
        const batch = dinoTodo.slice(at, at + BATCH_PANOS);
        const sources = await Promise.all(batch.map((p) => source(root, p.id)));
        const pixels = new Float32Array(batch.length * VIEWS * 3 * plane);
        sources.forEach((src, b) => {
          for (let v = 0; v < VIEWS; v++) renderView(src, viewHeading(v), VIEW_FOV, SIZE, SIZE, pixels, tensorWriter((b * VIEWS + v) * 3 * plane, DINO_MEAN, DINO_STD));
        });
        const { last_hidden_state: hidden } = await dino({ pixel_values: new Tensor('float32', pixels, [batch.length * VIEWS, 3, SIZE, SIZE]) });
        if (hidden.dims[1] !== tokens || hidden.dims[2] !== DINO_DIM) throw new Error(`Unexpected DINOv2 output shape ${hidden.dims}`);
        const data = hidden.data;
        batch.forEach((p, b) => {
          const mine = new Int8Array(each);
          const sum = new Float32Array(DINO_DIM);
          slots.forEach(({ view, columns }, slot) => {
            sum.fill(0);
            for (let r = DINO_ROWS[0]; r < DINO_ROWS[1]; r++) {
              for (const c of columns) {
                const from = ((b * VIEWS + view) * tokens + 1 + r * DINO_GRID + c) * DINO_DIM; // token 0 is the class token
                for (let d = 0; d < DINO_DIM; d++) sum[d] += data[from + d];
              }
            }
            let norm = 0;
            for (let d = 0; d < DINO_DIM; d++) norm += sum[d] * sum[d];
            norm = Math.sqrt(norm) || 1;
            // A unit vector's components are small, so they are stretched to use the 8 bits.
            for (let d = 0; d < DINO_DIM; d++) mine[slot * DINO_DIM + d] = Math.max(-127, Math.min(127, Math.round((sum[d] / norm) * 127 * 8)));
          });
          have.set(p.id, mine);
        });
        const done = Math.min(at + BATCH_PANOS, dinoTodo.length);
        if (done % 100 < BATCH_PANOS || done === dinoTodo.length) console.log(`  ${done}/${dinoTodo.length}  (${(done / ((Date.now() - started) / 1000)).toFixed(1)} panoramas/s)`);
        if (done % 400 < BATCH_PANOS) saveDino();
      }
      saveDino();
    }
  }

  // ---- technical quality and scenic appeal of each view ----
  const tokenizer = await AutoTokenizer.from_pretrained(MODEL);
  const text = await CLIPTextModelWithProjection.from_pretrained(MODEL, { dtype: 'fp32' });
  const groups = [QUALITY_GOOD, QUALITY_BAD, SCENIC, ORDINARY];
  const phrases = groups.flat().map((p) => `a photo of ${p}`);
  const { text_embeds } = await text(tokenizer(phrases, { padding: true, truncation: true }));
  const prompts = phrases.map((_, i) => {
    const e = Float32Array.from(text_embeds.data.slice(i * DIM, (i + 1) * DIM));
    const norm = Math.hypot(...e);
    return e.map((v) => v / norm);
  });
  const offsets = [];
  let offset = 0;
  for (const group of groups) (offsets.push(offset), offset += group.length);
  const probability = (mine, view, positive, negative) => {
    const from = offsets[positive], to = from + groups[positive].length;
    const negativeFrom = offsets[negative], negativeTo = negativeFrom + groups[negative].length;
    const indices = [...Array(to - from).keys()].map((i) => from + i).concat([...Array(negativeTo - negativeFrom).keys()].map((i) => negativeFrom + i));
    const logits = indices.map((i) => {
      let dot = 0;
      for (let d = 0; d < DIM; d++) dot += prompts[i][d] * mine[view * DIM + d];
      return 100 * dot;
    });
    const top = Math.max(...logits);
    const weights = logits.map((logit) => Math.exp(logit - top));
    const positiveWeight = weights.slice(0, to - from).reduce((a, b) => a + b, 0);
    return positiveWeight / weights.reduce((a, b) => a + b, 0);
  };
  const upperHalfMean = (values) => {
    const sorted = [...values].sort((a, b) => b - a);
    return sorted.slice(0, VIEWS / 2).reduce((a, b) => a + b, 0) / (VIEWS / 2);
  };
  const bestOf = (values) => values.reduce((best, value, i) => (value > values[best] ? i : best), 0);

  const scores = {};
  for (const pano of panos) {
    const mine = known.get(pano.id);
    if (!mine) continue;
    const qualityViews = [], scenicViews = [];
    for (let v = 0; v < VIEWS; v++) {
      qualityViews.push(Number(probability(mine, v, 0, 1).toFixed(3)));
      scenicViews.push(Number(probability(mine, v, 2, 3).toFixed(3)));
    }
    const bestQuality = bestOf(qualityViews);
    const bestScenic = bestOf(scenicViews);
    const quality = Number(upperHalfMean(qualityViews).toFixed(3));
    const scenic = Number(upperHalfMean(scenicViews).toFixed(3));
    scores[pano.id] = {
      qualityViews,
      scenicViews,
      bestQuality,
      bestScenic,
      quality,
      scenic,
      usableViews: qualityViews.filter((value) => value >= 0.5).length,
      // Backward-compatible names for older graph/gallery code.
      views: scenicViews,
      best: bestQuality,
      appeal: scenic,
    };
  }
  fs.writeFileSync(scoresFile, JSON.stringify(scores));

  // ---- thumbnails of the best view ----
  const stamp = path.join(root, 'public', 'panos', 'thumbs', '.best');
  const stamped = fs.existsSync(stamp) ? new Set(JSON.parse(fs.readFileSync(stamp, 'utf8'))) : new Set();
  const TW = 320, TH = 180;
  let made = 0;
  for (const pano of panos) {
    const score = scores[pano.id];
    const key = `quality-v1:${pano.id}:${score?.bestQuality}`;
    if (!score || stamped.has(key)) continue;
    const src = await sharp(path.join(root, 'public', 'panos', `${pano.id}.jpg`)).resize(SRC_W, SRC_H, { fit: 'fill' }).removeAlpha().raw().toBuffer();
    const out = Buffer.alloc(TW * TH * 3);
    renderView(src, viewHeading(score.bestQuality), 90, TW, TH, out, (o, x, y, r, g, b) => {
      const i = (y * TW + x) * 3;
      o[i] = r;
      o[i + 1] = g;
      o[i + 2] = b;
    });
    await sharp(out, { raw: { width: TW, height: TH, channels: 3 } }).jpeg({ quality: 80 }).toFile(path.join(root, 'public', 'panos', 'thumbs', `${pano.id}.jpg`));
    stamped.add(key);
    made++;
  }
  fs.writeFileSync(stamp, JSON.stringify([...stamped]));

  const percentile = (values, q) => values[Math.floor(q * (values.length - 1))];
  const qualities = Object.values(scores).map((s) => s.quality).sort((a, b) => a - b);
  const scenic = Object.values(scores).map((s) => s.scenic).sort((a, b) => a - b);
  console.log(
    `Scored ${qualities.length} panoramas; quality 10th/median/90th ${percentile(qualities, 0.1)}/${percentile(qualities, 0.5)}/${percentile(qualities, 0.9)}, ` +
    `scenic ${percentile(scenic, 0.1)}/${percentile(scenic, 0.5)}/${percentile(scenic, 0.9)}. ${made} thumbnails redrawn.`
  );
}

if (process.argv[1] === fileURLToPath(import.meta.url)) await main();
