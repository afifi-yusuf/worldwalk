// Seam x-ray: why the trip joins two panoramas where it does.
//
// The graph keeps only each seam's total cost. Its pixel part is worked out
// again here the way scripts/build-graph.mjs scores a seam: both panoramas at
// 720 x 360, 4 x 4 degree cells over a band from 44 degrees up to 20 down, and
// in each cell the brightness pattern, two colour axes and edge strength,
// compared across the 24 degree strip the blend covers. What the total has
// beyond that came from the CLIP and DINOv2 terms.

// These must match scripts/build-graph.mjs.
const WIDTH = 720;
const HEIGHT = 360;
const CELL = 8;
const HEADINGS = WIDTH / CELL;
const CELL_DEG = 360 / HEADINGS;
const LAT_TOP = 44;
const LAT_BOTTOM = -20;
const ROWS = (LAT_TOP - LAT_BOTTOM) / CELL_DEG;
const ROW0 = ((90 - LAT_TOP) / 180) * HEIGHT;
const BAND = ROWS * CELL + 1; // one row more, for the last row's edge strength
const STRIP = 6; // cells across: 24 degrees
const WEIGHTS = [1.0, 0.7, 0.7, 1.5];
const MEAN_WEIGHT = 0.5;
const DIM = STRIP * ROWS * 4 + 1;

const TYPICAL_CELL = 0.15; // a cell this different (root mean square) is drawn at full strength
const MODE_NAMES = { pixels: 'Pixels', clip: 'CLIP', dino: 'DINO', both: 'Both' };
const FEATURE_NAMES = { clip: 'CLIP', dino: 'DINOv2', both: 'CLIP + DINOv2' };

const work = document.createElement('canvas');
work.width = WIDTH;
work.height = HEIGHT;
const workContext = work.getContext('2d', { willReadFrequently: true });

// The band of rows the graph compares, at the graph's resolution.
function bandOf(image) {
  workContext.imageSmoothingEnabled = true;
  workContext.imageSmoothingQuality = 'high';
  workContext.drawImage(image, 0, 0, WIDTH, HEIGHT);
  const { data } = workContext.getImageData(0, ROW0, WIDTH, BAND);
  const luma = new Float32Array(WIDTH * BAND);
  for (let i = 0; i < WIDTH * BAND; i++) luma[i] = (0.299 * data[i * 4] + 0.587 * data[i * 4 + 1] + 0.114 * data[i * 4 + 2]) / 255;
  return { data, luma };
}

function cellOf({ data, luma }, col, row, out, o) {
  let y = 0, c1 = 0, c2 = 0, edge = 0;
  for (let dy = 0; dy < CELL; dy++) {
    const py = row * CELL + dy;
    for (let dx = 0; dx < CELL; dx++) {
      const px = col * CELL + dx;
      const i = py * WIDTH + px;
      const r = data[i * 4] / 255, g = data[i * 4 + 1] / 255, b = data[i * 4 + 2] / 255;
      y += luma[i];
      c1 += r - g;
      c2 += b - (r + g) / 2;
      edge += Math.abs(luma[py * WIDTH + ((px + 1) % WIDTH)] - luma[i]) + Math.abs(luma[(py + 1) * WIDTH + px] - luma[i]);
    }
  }
  const count = CELL * CELL;
  out[o] = y / count;
  out[o + 1] = c1 / count;
  out[o + 2] = c2 / count;
  out[o + 3] = edge / count;
}

// The strip centred on the seam at heading index h, as the graph describes it.
function descriptor(band, h) {
  const cells = new Float32Array(STRIP * ROWS * 4);
  for (let s = 0; s < STRIP; s++) {
    const col = (h - STRIP / 2 + s + HEADINGS) % HEADINGS;
    for (let row = 0; row < ROWS; row++) cellOf(band, col, row, cells, (s * ROWS + row) * 4);
  }
  let mean = 0;
  for (let i = 0; i < STRIP * ROWS; i++) mean += cells[i * 4];
  mean /= STRIP * ROWS;
  const out = new Float32Array(DIM);
  for (let i = 0; i < STRIP * ROWS; i++) {
    out[i * 4] = (cells[i * 4] - mean) * WEIGHTS[0];
    out[i * 4 + 1] = cells[i * 4 + 1] * WEIGHTS[1];
    out[i * 4 + 2] = cells[i * 4 + 2] * WEIGHTS[2];
    out[i * 4 + 3] = cells[i * 4 + 3] * WEIGHTS[3];
  }
  out[DIM - 1] = mean * MEAN_WEIGHT * Math.sqrt(STRIP * ROWS);
  return out;
}

// Heading in degrees from the image's centre -> the graph's heading index.
const headingIndex = (deg) => ((Math.round((deg + 180) / CELL_DEG) % HEADINGS) + HEADINGS) % HEADINGS;

// The pixel term of a seam, and how much each cell of the strip contributed.
export function pixelTerm(imageA, exit, imageB, entry) {
  const a = descriptor(bandOf(imageA), headingIndex(exit));
  const b = descriptor(bandOf(imageB), headingIndex(entry));
  const cells = new Float32Array(STRIP * ROWS); // s * ROWS + row
  let sum = 0;
  for (let i = 0; i < DIM; i++) {
    const d = (a[i] - b[i]) ** 2;
    sum += d;
    if (i < DIM - 1) cells[i >> 2] += d;
  }
  return { rms: Math.sqrt(sum / DIM), cells };
}

// The strip of an equirectangular image the graph compared: 24 degrees across,
// centred on the seam, over the band of rows it uses.
function drawStrip(canvas, image, deg) {
  const context = canvas.getContext('2d');
  const w = image.naturalWidth || image.width;
  const h = image.naturalHeight || image.height;
  const width = ((STRIP * CELL_DEG) / 360) * w;
  const top = ((90 - LAT_TOP) / 180) * h;
  const height = ((LAT_TOP - LAT_BOTTOM) / 180) * h;
  const left = ((((deg - (STRIP * CELL_DEG) / 2) / 360 + 0.5) % 1) + 1) % 1 * w;
  context.imageSmoothingQuality = 'high';
  const first = Math.min(width, w - left);
  context.drawImage(image, left, top, first, height, 0, 0, (first / width) * canvas.width, canvas.height);
  if (first < width) {
    context.drawImage(image, 0, top, width - first, height, (first / width) * canvas.width, 0, (1 - first / width) * canvas.width, canvas.height);
  }
  // Where the cut sits before it is bent to follow the streets.
  context.strokeStyle = 'rgba(255, 90, 70, 0.9)';
  context.setLineDash([4, 4]);
  context.lineWidth = 1.5;
  context.beginPath();
  context.moveTo(canvas.width / 2, 0);
  context.lineTo(canvas.width / 2, canvas.height);
  context.stroke();
}

function drawDifference(canvas, cells) {
  const context = canvas.getContext('2d');
  const cw = canvas.width / STRIP;
  const ch = canvas.height / ROWS;
  for (let s = 0; s < STRIP; s++) {
    for (let row = 0; row < ROWS; row++) {
      const t = Math.min(Math.sqrt(cells[s * ROWS + row] / 4) / TYPICAL_CELL, 1);
      context.fillStyle = `oklch(${0.2 + 0.68 * t} ${0.02 + 0.15 * t} ${70 - 40 * t})`;
      context.fillRect(s * cw, row * ch, Math.ceil(cw), Math.ceil(ch));
    }
  }
  context.strokeStyle = 'rgba(0, 0, 0, 0.35)';
  context.lineWidth = 1;
  for (let s = 1; s < STRIP; s++) context.strokeRect(s * cw, 0, 0, canvas.height);
  for (let row = 1; row < ROWS; row++) context.strokeRect(0, row * ch, canvas.width, 0);
}

const ordinal = (n) => `${n}${n % 100 >= 11 && n % 100 <= 13 ? 'th' : ['th', 'st', 'nd', 'rd'][n % 10] ?? 'th'}`;
const format = (cost) => cost.toFixed(3);

// panel: an element to fill; graph: the journey graph; thumb(node): a thumbnail URL.
export function initXray({ panel, graph, thumb }) {
  const cityNodes = new Map();
  graph.nodes.forEach((node, i) => {
    if (!cityNodes.has(node.city)) cityNodes.set(node.city, []);
    cityNodes.get(node.city).push(i);
  });
  // A panorama's best seam into a city, in one way of scoring.
  function edgeInto(m, node, city) {
    for (let e = m.edgeStart[node]; e < m.edgeStart[node + 1]; e++) if (graph.nodes[m.edgeTo[e]].city === city) return e;
    return -1;
  }

  const el = (tag, className, text) => {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined) node.textContent = text;
    return node;
  };
  const canvas = (width, height) => Object.assign(document.createElement('canvas'), { width, height });

  const kicker = el('p', 'xray-kicker', 'Seam x-ray');
  const title = el('h2', 'xray-title');
  const sub = el('p', 'xray-sub');
  const empty = el('p', 'xray-empty');
  const body = el('div', 'xray-body');

  const stripA = canvas(96, 256);
  const stripB = canvas(96, 256);
  const difference = canvas(96, 256);
  const nameA = el('figcaption');
  const nameB = el('figcaption');
  const figures = el('div', 'xray-strips');
  for (const [art, caption] of [
    [stripA, nameA],
    [stripB, nameB],
    [difference, el('figcaption', '', 'Difference')],
  ]) {
    const figure = el('figure');
    figure.append(art, caption);
    figures.append(figure);
  }

  const bar = el('div', 'xray-bar');
  const pixelBar = el('span', 'pixels');
  const featureBar = el('span', 'features');
  bar.append(pixelBar, featureBar);
  const terms = el('dl', 'xray-terms');
  const row = (label, swatch) => {
    const name = el('span', '', label);
    const dt = el('dt');
    if (swatch) dt.append(el('i', `swatch ${swatch}`));
    dt.append(name);
    const dd = el('dd');
    terms.append(dt, dd);
    return { dt, dd, name };
  };
  const pixelRow = row('Pixels', 'pixels');
  const featureRow = row('', 'features');
  const totalRow = row('Total');
  const rank = el('p', 'xray-rank');
  const readout = el('div', 'xray-readout');
  readout.append(el('p', 'xray-label', 'Seam cost (lower joins better)'), bar, terms, rank);
  const main = el('div', 'xray-main');
  main.append(figures, readout);
  const modesLabel = el('p', 'xray-label', 'Leaving this panorama, each way of scoring would pick');
  const modes = el('ul', 'xray-modes');
  const note = el('p', 'xray-note', 'Trips also weigh scenery and detours, so they don’t always take the cheapest seam.');

  body.append(main, modesLabel, modes, note);
  panel.replaceChildren(kicker, title, sub, empty, body);

  let shown = null;
  let drawn = false;

  function describe(seam) {
    const m = graph.modes ? graph.modes[seam.mode] : graph;
    const cityA = graph.nodes[seam.a].city;
    const cityB = graph.nodes[seam.b].city;
    const nameOf = (city) => graph.cities[city].name;
    title.textContent = `${nameOf(cityA)} → ${nameOf(cityB)}`;
    sub.textContent = `Seam ${seam.number} of ${seam.count}${graph.modes ? ` · scored by ${MODE_NAMES[seam.mode] ?? seam.mode}` : ''}`;
    nameA.textContent = nameOf(cityA);
    nameB.textContent = nameOf(cityB);

    // Where this seam stands among every seam between the two cities.
    const costs = [];
    for (const node of cityNodes.get(cityA) ?? []) {
      const e = edgeInto(m, node, cityB);
      if (e >= 0) costs.push(m.edgeCost[e] / 10000);
    }
    const position = 1 + costs.filter((c) => c < seam.cost - 1e-6).length;
    rank.textContent =
      position === 1
        ? `The cheapest of ${costs.length} seams from ${nameOf(cityA)} into ${nameOf(cityB)}.`
        : `${ordinal(position)} cheapest of ${costs.length} seams from ${nameOf(cityA)} into ${nameOf(cityB)}.`;

    // What each way of scoring picks from the same panorama.
    modes.replaceChildren();
    for (const name of Object.keys(graph.modes ?? {})) {
      const other = graph.modes[name];
      const e = edgeInto(other, seam.a, cityB);
      const item = el('li');
      item.append(el('span', 'mode', MODE_NAMES[name] ?? name));
      if (e < 0) {
        item.append(el('span', 'verdict', 'no seam into this city'));
      } else {
        const to = other.edgeTo[e];
        const turn = (a, b) => Math.abs(((a - b + 540) % 360) - 180);
        const off = Math.max(turn(other.edgeExit[e], seam.exit), turn(other.edgeEntry[e], seam.entry));
        let verdict;
        if (to !== seam.b) verdict = `another ${nameOf(cityB)} panorama`;
        else if (off < 1) verdict = 'this seam';
        else verdict = `same pair, cut ${Math.round(off)}° away`;
        item.classList.toggle('same', to === seam.b && off < 1);
        item.append(el('span', 'verdict', verdict));
        if (to !== seam.b) {
          const img = el('img');
          img.src = thumb(to);
          img.alt = '';
          item.append(img);
        }
      }
      if (name === seam.mode) item.classList.add('current');
      modes.append(item);
    }
  }

  function measure(seam) {
    const { rms, cells } = pixelTerm(seam.imageA, seam.exit, seam.imageB, seam.entry);
    drawStrip(stripA, seam.imageA, seam.exit);
    drawStrip(stripB, seam.imageB, seam.entry);
    drawDifference(difference, cells);
    const usesFeatures = graph.modes && seam.mode !== 'pixels';
    // Without the model terms the total is the pixel term itself; with them,
    // the pixel part is the one worked out here, so it is approximate.
    const pixels = usesFeatures ? Math.min(rms, seam.cost) : seam.cost;
    const features = usesFeatures ? Math.max(seam.cost - rms, 0) : 0;
    pixelRow.dd.textContent = `${usesFeatures ? '≈ ' : ''}${format(pixels)}`;
    featureRow.name.textContent = FEATURE_NAMES[seam.mode] ?? '';
    featureRow.dd.textContent = `≈ ${format(features)}`;
    featureRow.dt.hidden = featureRow.dd.hidden = !usesFeatures;
    totalRow.dd.textContent = format(seam.cost);
    const scale = Math.max(seam.cost, 0.12);
    pixelBar.style.width = `${(100 * pixels) / scale}%`;
    featureBar.style.width = `${(100 * features) / scale}%`;
    return rms;
  }

  return {
    // seam: { key, a, b, exit, entry, cost, mode, number, count, imageA, imageB } or null.
    update(seam) {
      const key = seam ? seam.key : 'none';
      if (key === shown && (drawn || !seam?.imageA || !seam?.imageB)) return;
      if (key !== shown) {
        shown = key;
        drawn = false;
        empty.hidden = Boolean(seam);
        body.hidden = !seam;
        if (!seam) {
          title.textContent = '';
          sub.textContent = '';
          empty.textContent = 'Start a trip to see why its seams are where they are.';
          return;
        }
        describe(seam);
        for (const art of [stripA, stripB, difference]) art.getContext('2d').clearRect(0, 0, art.width, art.height);
        pixelRow.dd.textContent = featureRow.dd.textContent = '…';
        totalRow.dd.textContent = format(seam.cost);
      }
      if (seam.imageA && seam.imageB) {
        drawn = true;
        try {
          measure(seam);
        } catch (error) {
          // A panorama from another origin without CORS headers cannot be read back.
          console.warn('Seam x-ray could not read the panoramas', error);
          pixelRow.dd.textContent = featureRow.dd.textContent = '–';
        }
      }
    },
  };
}
