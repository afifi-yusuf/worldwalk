# WorldWalk app — how it works and how to run it

The app turns a set of street-level 360° panoramas into journeys: one continuous panorama that carries you from one place to another as you rotate. It has three parts:

- a **Python pipeline** that downloads panoramas, embeds them, builds a transition graph, plans journeys and estimates each transition;
- a **FastAPI server** for the data and the planner;
- a **browser app** (plain ES modules + WebGL2, no build step) that renders journeys in real time and collects human judgements.

## Quick start

```bash
cd worldwalk
uv sync                                 # Python 3.12 venv with torch, transformers, sentence-transformers

# 1. Data (Panoramax needs no key; Mapillary needs MAPILLARY_ACCESS_TOKEN in .env)
uv run worldwalk fetch panoramax --place Paris --max 50
uv run worldwalk fetch panoramax --place Chamonix --max 40
uv run worldwalk fetch mapillary --place Tokyo --max 200
uv run worldwalk places                 # list built-in places, or pass --bbox

# 2. Processing
uv run worldwalk level                  # horizon levelling (do this before embedding)
uv run worldwalk embed --models dinov2,siglip2,embeddinggemma2,clip,gist,colorhist,tiny
uv run worldwalk graph --model dinov2,embeddinggemma2,siglip2

# 3. App
uv run worldwalk serve                  # http://127.0.0.1:8000
```

`uv run worldwalk status` summarises the dataset. All data lives in `data/` (git-ignored); set `WORLDWALK_DATA` to put it elsewhere.

Approximate costs on an M4 MacBook (410 panoramas × 8 views): levelling 20 s; DINOv2 90 s; SigLIP2 75 s; CLIP 25 s; EmbeddingGemma 2 ~9 min; classic baselines a few seconds each; each graph about 3 s; planning a journey well under a second, plus ~50 ms per transition estimate (cached).

## Data sources

| source | command | notes |
|---|---|---|
| Mapillary API v4 | `fetch mapillary --place X` | Main large-scale source. Searches a quadtree of bounding boxes (`is_pano=true`) and downloads `thumb_2048_url` immediately, because those URLs expire. |
| Panoramax | `fetch panoramax --place X` | Open, keyless STAC API. Coverage is densest in France, but also includes Brussels, San Francisco and Tokyo. This is what the bundled demo data uses. |
| Google Street View | `fetch streetview --lat --lon` | Paid fallback for specific places. Assembles 6 cube faces into an equirectangular image (6 billed requests, ~$0.04 per pano). Capped per run (`--budget`) and over its lifetime (`WORLDWALK_GSV_MAX_TOTAL`). Its terms restrict long-term storage. |
| Local folder | `import /path --place X` | Imports any 2:1 equirectangular images, e.g. the Mapillary Metropolis panoramas. Reads GPS from EXIF when present. |
| Synthetic | `fetch synthetic --max 25` | Procedural city, desert, forest, snow and coast scenes, for tests and offline demos. |

Every panorama is normalised to 2048×1024 (`data/panos/`), with a 512×256 thumbnail. Fetching spreads choices out spatially (`--min-spacing`, `--per-sequence`) so nearest-neighbour search isn't dominated by near-identical consecutive frames.

## Pipeline

### 1. Levelling (`level.py`)
Panoramas from handheld or helmet cameras are often several degrees off level, which makes horizons disagree when two are blended. For each panorama, LSD line segments in 8 perspective views give near-vertical segments. Each one defines a great-circle normal, and RANSAC plus SVD finds the vertical vanishing point. The resulting rotation is stored in the manifest (`level`) and applied when sampling, so images are never resampled. On the demo set it corrected 323 of 410 panoramas (median tilt 3.95°).

### 2. Views, descriptors, embeddings (`embed/`, `descriptors.py`)
Each panorama is split into **8 perspective views** (90° FOV, 45° apart). A graph node is a *(panorama, view)* pair, because a transition only needs the region on screen during the blend to be compatible, not the whole panorama.

Embedders (all L2-normalised; ✓ = text prompts):

| name | model | text |
|---|---|---|
| `dinov2` | facebook/dinov2-base, CLS token | |
| `siglip2` | google/siglip2-base-patch16-224 | ✓ |
| `clip` | openai/clip-vit-base-patch32 | ✓ |
| `embeddinggemma2` | google/embeddinggemma-2 (multimodal, 768-d; bf16, 70 image tokens) | ✓ |
| `gist` | Oliva & Torralba GIST, the descriptor Kaneva et al. (2010) used | |
| `colorhist` | HSV histogram | |
| `tiny` | 16×16 Lab thumbnail | |

To add a model, subclass `Embedder` in `embed/` and register it in `embed/__init__.py:REGISTRY`.

The cheap pixel **descriptors** (a 32×24 Lab patch of the transition region, plus row profiles of brightness and edge energy) let us rerank embedding neighbours by how well they are likely to *blend*, not only by what they show.

### 3. Graph (`graph.py`)
For every view node: take the top-48 cosine neighbours in other panoramas, excluding the same capture sequence and anything closer than `--min-dist` metres. Each candidate is scored as

`quality = w_embed·rank(sim) + w_struct·NCC(patch) + w_layout·corr(row profiles) + w_color·exp(-ΔE/25)`

and the best `--k` per node are kept. Every component is stored, so the weights can be changed at query time; the app exposes them under *Advanced*.

### 4. Planning
A journey alternates *transitions* (between panoramas) and *rotations* (within one). Every node has an `in` and an `out` copy, so after entering a panorama you must rotate at least 90° before leaving it. A layered Bellman–Ford DP finds the cheapest path with exactly *t* transitions for every *t*. We then pick the *t* whose total rotation best matches the requested length (720°, 1000°, 2000°, …), preferring loop-free paths.

Prompts are just costs:
- **Through** (style): adds `λ·(1 − prompt score)` to every node, so the path drifts towards matching scenes.
- **To: a description**: makes the 24 best-matching views the destination.
- **Waypoints**: chains legs ("Paris → a beach → a snowy mountain road").

Prompt scores come from a text-capable embedder, mapped to [0, 1] with robust z-scores.

### 5. Transitions (`transitions.py`)
For each hop, in local coordinates around the matched views:
- **Alignment**: template matching over 10 scales and ±18° yaw / ±10° pitch on illumination-normalised images. This finds `B(q) ≈ A(s·q + (dyaw, dpitch))`, and is only accepted if it beats identity by more than 0.03 NCC. On synthetic ground truth it recovers shifts exactly and scale to within the grid step.
- **Colour**: mean and std per channel in linear RGB for both sides.
- **Seam**: a DP minimum-cost vertical seam through `|A − B|`, the same idea as image quilting.
- **Flow**: smoothed DIS optical flow, for morph-style warps.
- **Scores**: aligned NCC, gradient correlation, ΔE, seam cost, and a combined quality.

Results are cached in `data/cache/transitions/`.

### 6. Rendering (`web/js/shaders.js`, `render.py`)
The viewer works on an unbounded yaw axis Φ. Panorama *i* is sampled at local yaw `Φ + offset_i`, and transition *i* sits at `Φ = C_i`. Inside a transition window both panoramas are sampled with a geometric morph: A at `p + t·D(p)`, B at `p − (1−t)·D(p)`, where `D(p) = M(p + F(p)) − p`. Both samples then show the same structure while the geometry slides from A's to B's.

Blending methods:
- **real time** (shader): `cut`, `linear`, `cosine`, `multiband` (a Laplacian pyramid built from mipmap levels), `seam`, `seam_multiband`;
- **offline only** (`render.py`): `pyramid` (true Burt–Adelson) and `poisson` (gradient-domain, mixed gradient field).

Colour correction pulls both sides towards their midpoint statistics over a window 2× wider than the blend. `render.py` mirrors the shader exactly; a headless-Chrome screenshot and the Python render of the same journey and yaw match. Offline metrics therefore measure what users see.

## The web app

- **Journey**: choose a start, a destination (a place or a description), optional *Through*/waypoint prompts and a length; then ride the result. Drag, use the arrow keys, or press <kbd>Space</kbd> to auto-rotate; <kbd>N</kbd>/<kbd>P</kbd> jump between transitions. The *Blending* panel switches method, alignment, colour correction, linear light, widths and band count live, and can overlay windows and seams. A rating prompt (1–5) appears at each transition; ratings go to `data/ratings.jsonl` with the method and all scores. Journeys get shareable URLs: `#journey/<id>` or `#journey/<id>@<yaw>`.
- **Explore**: a map of all panoramas, with a viewer for any one of them. It shows the graph's best transitions out of the view you're facing (preview any of them in place), a side-by-side comparison of every embedding model's nearest views for the same query, and text prompt search.
- **Study**: a blind 2AFC comparison. One transition is rendered two ways side by side in a shared camera that sweeps through it, and you pick the smoother one (<kbd>←</kbd>/<kbd>↓</kbd>/<kbd>→</kbd>). Answers go to `data/study.jsonl`; results are shown as win rates and Bradley–Terry strengths.

## Research commands

```bash
uv run worldwalk eval retrieval --models dinov2,siglip2,clip,embeddinggemma2,gist,colorhist,tiny --n 200 --k 5
uv run worldwalk eval blending --model dinov2 --n 50       # artefact metrics per blending condition
uv run worldwalk eval study                                 # 2AFC results (Bradley–Terry)
uv run worldwalk eval ratings                               # mean rating per condition + Spearman vs scores
uv run worldwalk journey --start <id> --end <id> --degrees 2000 --bake long.jpg   # one long panorama image
```

`eval retrieval` asks whether embedding similarity finds views that blend well. Per model it reports mean blendability with a bootstrap CI, the share of good transitions, and the Spearman correlation between similarity and blendability on random pairs. `eval blending` reports ghosting, seam contrast and colour step for each blending condition (lower is better). Outputs (CSV + JSON) go to `data/eval/`.

The blendability scores are pixel-level proxies, so they naturally favour low-level descriptors. Treat them as diagnostics, and use the Study page and ratings to measure what people actually perceive.

## Code map

```
src/worldwalk/
  config.py        paths, constants, .env loading
  geometry.py      spherical conventions, equirect <-> perspective sampling
  store.py         manifest (data/manifest.jsonl), image normalisation
  cities.py        built-in places and bounding boxes
  sources/         mapillary, panoramax, streetview, local, synthetic, shared ingest
  level.py         vertical-vanishing-point levelling
  embed/           embedder registry, HF + classic models, batch pipeline
  descriptors.py   cheap per-view pixel descriptors
  graph.py         graph build + layered-DP planner
  transitions.py   alignment, colour, seam, flow, scores
  journey.py       global yaw layout, journey JSON
  render.py        reference renderer (all methods), method sheets
  evaluate.py      retrieval / blending / study / rating analyses
  server.py        FastAPI app
  cli.py           `worldwalk` command
web/
  index.html, css/app.css
  js/shaders.js    GLSL — keep in sync with render.py
  js/viewer.js     WebGL2 journey renderer, texture-array cache, controls
  js/journey.js    planner UI, HUD, minimap, ratings
  js/explore.js    map, neighbours, model comparison, prompt search
  js/study.js      2AFC study
tests/             pytest suite (synthetic data; no network or GPU needed)
```

Run the tests with `uv run pytest`.

## Known limitations

- Similarity alignment is a global scale + vertical shift around the transition centre. Strong perspective differences need the flow mode or a homography.
- The shader's multi-band blend uses mipmaps (2×2 box filters) as its Gaussian pyramid. `render.py --method pyramid` is the exact version.
- Nodes are 8 discrete views; transition yaws are refined by up to ±18° during estimation, not during search.
- Mapillary search was written against the v4 docs but has not been run here without a token; check `fetch mapillary` on a small `--max` first.
