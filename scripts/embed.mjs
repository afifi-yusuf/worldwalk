// Looks at every panorama with CLIP (a pretrained image-and-text model) so the
// route builder knows what each direction shows, not just its pixels.
//
// Each panorama is cut into VIEWS ordinary perspective views, one every 30
// degrees. Each view gets:
//   - an embedding: two views with similar embeddings show the same kind of
//     scene, which the seam search uses alongside its pixel comparison;
//   - an appeal score: how much more the view resembles the GOOD phrases
//     below than the BAD ones. That is what keeps landmarks and handsome
//     streets in and car roofs, walls and motorways out.
//
//   data/clip/ids.json, views.f32   embeddings, [panorama][view][512]
//   data/clip/scores.json           per panorama: appeal of each view, best view
//   public/panos/thumbs/<id>.jpg    replaced by the best view
//
// Runs on the CPU; the model (about 350 MB) is fetched from Hugging Face the
// first time. Embeddings are kept, so a rerun only does new panoramas, and
// changing the phrases only costs a second or two.

import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import sharp from 'sharp';
import { AutoTokenizer, CLIPTextModelWithProjection, CLIPVisionModelWithProjection, Tensor } from '@huggingface/transformers';

export const VIEWS = 12;
export const DIM = 512;
const MODEL = 'Xenova/clip-vit-base-patch32';
const SIZE = 224;
const VIEW_FOV = 80; // degrees, horizontal and vertical
const SRC_W = 1536, SRC_H = 768;
const BATCH_PANOS = 4;

const GOOD = [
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
const BAD = [
  'a blurry photo',
  'the roof of a car',
  'the inside of a vehicle',
  'a bicycle helmet',
  'a blank wall',
  'a car park',
  'a motorway with traffic',
  'a dark tunnel',
  'a construction site with fences',
  'a dull suburban road',
  'an empty road in the countryside',
  'the side of a truck or a bus',
  'a dark photo at night',
  'an indoor room',
  'a plain office block',
  'trees and bushes blocking the view',
  'an overexposed white sky',
  'a close-up of a pole, a pillar or a post',
  'something right in front of the camera blocking the view',
  'a narrow dark alley',
  'scaffolding',
];

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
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

  // ---- appeal of each view ----
  const tokenizer = await AutoTokenizer.from_pretrained(MODEL);
  const text = await CLIPTextModelWithProjection.from_pretrained(MODEL, { dtype: 'fp32' });
  const phrases = [...GOOD, ...BAD].map((p) => `a photo of ${p}`);
  const { text_embeds } = await text(tokenizer(phrases, { padding: true, truncation: true }));
  const prompts = phrases.map((_, i) => {
    const e = Float32Array.from(text_embeds.data.slice(i * DIM, (i + 1) * DIM));
    const norm = Math.hypot(...e);
    return e.map((v) => v / norm);
  });

  const scores = {};
  for (const pano of panos) {
    const mine = known.get(pano.id);
    if (!mine) continue;
    const views = [];
    for (let v = 0; v < VIEWS; v++) {
      const logits = prompts.map((prompt) => {
        let dot = 0;
        for (let d = 0; d < DIM; d++) dot += prompt[d] * mine[v * DIM + d];
        return 100 * dot;
      });
      const top = Math.max(...logits);
      const weights = logits.map((l) => Math.exp(l - top));
      const total = weights.reduce((a, b) => a + b, 0);
      views.push(Number((weights.slice(0, GOOD.length).reduce((a, b) => a + b, 0) / total).toFixed(3)));
    }
    let best = 0;
    for (let v = 1; v < VIEWS; v++) if (views[v] > views[best]) best = v;
    const sorted = [...views].sort((a, b) => b - a);
    scores[pano.id] = {
      views,
      best,
      // A panorama is judged on its better half: nobody minds one dull direction.
      appeal: Number((sorted.slice(0, VIEWS / 2).reduce((a, b) => a + b, 0) / (VIEWS / 2)).toFixed(3)),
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
    const key = `${pano.id}:${score?.best}`;
    if (!score || stamped.has(key)) continue;
    const src = await sharp(path.join(root, 'public', 'panos', `${pano.id}.jpg`)).resize(SRC_W, SRC_H, { fit: 'fill' }).removeAlpha().raw().toBuffer();
    const out = Buffer.alloc(TW * TH * 3);
    renderView(src, viewHeading(score.best), 90, TW, TH, out, (o, x, y, r, g, b) => {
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

  const appeals = Object.values(scores).map((s) => s.appeal).sort((a, b) => a - b);
  const at = (q) => appeals[Math.floor(q * (appeals.length - 1))];
  console.log(`Scored ${appeals.length} panoramas; appeal 10th percentile ${at(0.1)}, median ${at(0.5)}, 90th ${at(0.9)}. ${made} thumbnails redrawn.`);
}

if (process.argv[1] === fileURLToPath(import.meta.url)) await main();
