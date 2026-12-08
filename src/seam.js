// Fits a seam to two panoramas once both are loaded.
//
// The graph only says at which heading two panoramas meet. A straight vertical
// cut there is easy to spot, so the cut is bent: inside a strip around the
// meeting heading it follows the path, top to bottom, along which the two
// pictures differ least (the dynamic-programming seam used for image
// stitching). The two pictures' average colours in the strip are also
// compared, so each can be nudged towards the other near the join.

const REACH = 18; // degrees the cut may stray either side of the meeting heading
const COLS = 48;
const ROWS = 128; // top of the sphere to the bottom
const MAX_STEP = 2; // columns the cut may move per row
const HOME = 0.012; // pull towards the middle, where the offline search compared the pictures

export const SEAM_REACH = REACH;
export const SEAM_ROWS = ROWS;

const canvas = document.createElement('canvas');
canvas.width = COLS;
canvas.height = ROWS;
const context = canvas.getContext('2d', { willReadFrequently: true });

// Pixels of the strip `lon` ± REACH degrees of an equirectangular image.
function strip(image, lon) {
  const w = image.naturalWidth || image.width;
  const h = image.naturalHeight || image.height;
  const width = ((2 * REACH) / 360) * w;
  let left = (((lon - REACH) / 360 + 0.5) % 1 + 1) % 1 * w;
  context.clearRect(0, 0, COLS, ROWS);
  // The strip may run off the right edge and continue from the left one.
  const first = Math.min(width, w - left);
  context.drawImage(image, left, 0, first, h, 0, 0, (first / width) * COLS, ROWS);
  if (first < width) context.drawImage(image, 0, 0, width - first, h, (first / width) * COLS, 0, (1 - first / width) * COLS, ROWS);
  return context.getImageData(0, 0, COLS, ROWS).data;
}

const linear = (v) => (v / 255) ** 2.2;

// exit: heading of the meeting line in image A; entry: the same line in image B
// (degrees from each image's centre).
// Returns { curve, gainA, gainB }: curve[row] is the cut's offset in degrees at
// each row (row 0 = bottom of the sphere), gains are per-channel multipliers.
export function fitSeam(imageA, exit, imageB, entry) {
  const a = strip(imageA, exit).slice();
  const b = strip(imageB, entry);

  // How different the two pictures are at each cell, plus how different their
  // horizontal detail is, so the cut prefers places where both are plain.
  const diff = new Float32Array(COLS * ROWS);
  const sumA = [0, 0, 0], sumB = [0, 0, 0];
  let counted = 0;
  for (let y = 0; y < ROWS; y++) {
    for (let x = 0; x < COLS; x++) {
      const i = (y * COLS + x) * 4;
      const j = (y * COLS + Math.min(x + 1, COLS - 1)) * 4;
      let colour = 0, detail = 0;
      for (let c = 0; c < 3; c++) {
        colour += Math.abs(a[i + c] - b[i + c]);
        detail += Math.abs(a[j + c] - a[i + c] - (b[j + c] - b[i + c]));
      }
      diff[y * COLS + x] = (colour + 2 * detail) / (3 * 255) + HOME * Math.abs(x - COLS / 2);
      // Colour is compared around eye level, away from sky glare and the road.
      if (y > ROWS * 0.25 && y < ROWS * 0.65) {
        for (let c = 0; c < 3; c++) (sumA[c] += linear(a[i + c])), (sumB[c] += linear(b[i + c]));
        counted++;
      }
    }
  }

  // Cheapest path from the top row to the bottom row.
  const total = new Float32Array(COLS * ROWS);
  const from = new Int8Array(COLS * ROWS);
  total.set(diff.subarray(0, COLS));
  for (let y = 1; y < ROWS; y++) {
    for (let x = 0; x < COLS; x++) {
      let best = Infinity, step = 0;
      for (let d = -MAX_STEP; d <= MAX_STEP; d++) {
        const px = x + d;
        if (px < 0 || px >= COLS) continue;
        const t = total[(y - 1) * COLS + px] + 0.004 * Math.abs(d);
        if (t < best) (best = t), (step = d);
      }
      total[y * COLS + x] = best + diff[y * COLS + x];
      from[y * COLS + x] = step;
    }
  }
  const path = new Float32Array(ROWS);
  let x = 0;
  for (let c = 1; c < COLS; c++) if (total[(ROWS - 1) * COLS + c] < total[(ROWS - 1) * COLS + x]) x = c;
  for (let y = ROWS - 1; y >= 0; y--) {
    path[y] = x;
    x += from[y * COLS + x];
  }

  // Smooth the steps out, and bring the cut back to the meeting heading at
  // the very top and bottom, where every heading is the same point anyway.
  const curve = new Float32Array(ROWS);
  for (let y = 0; y < ROWS; y++) {
    let sum = 0, n = 0;
    for (let d = -3; d <= 3; d++) if (y + d >= 0 && y + d < ROWS) (sum += path[y + d]), n++;
    const taper = Math.min(1, Math.sin((Math.PI * (y + 0.5)) / ROWS) * 2.5);
    curve[ROWS - 1 - y] = ((sum / n + 0.5) / COLS - 0.5) * 2 * REACH * taper;
  }

  // Each picture moves half way (in ratio terms) to the other's colour.
  const clamp = (v) => Math.min(1.3, Math.max(0.77, v));
  const gainA = sumA.map((s, c) => clamp(Math.sqrt((sumB[c] + 1e-4 * counted) / (s + 1e-4 * counted))));
  const gainB = gainA.map((g) => 1 / g);
  return { curve, gainA, gainB };
}
