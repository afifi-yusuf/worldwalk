# worldwalk

## Latest handoff

This branch's current stable result is `graph-r2-diverse-v3.json`: the diverse
quality/GPS/DINO selection over the expanded dataset, with 3,550 panorama nodes
across 71 represented cities. It is shared in the `worldwalk-data` Cloudflare
R2 bucket as both the active `web/graph.json` and the reproducible named snapshot
`web/graphs/graph-r2-diverse-v3.json`.

Keep this branch's current ranking behavior when rebuilding or deploying. It
ranks panoramas primarily by technical usefulness (clear, usable views for
transitions) and then selects for GPS + DINO visual diversity. It does **not**
rank the main pool by touristiness or landmark appeal. Scenic scoring is only a
small controlled quota/tie-breaker so routes can retain some visual interest
without returning to the older plaza- and landmark-heavy behavior. Use
`npm run build-diverse`, not the legacy appeal-selection configuration.

The merged R2 snapshot preserves the previous data and adds the new prepared
panoramas: 9,297 Mapillary panoramas in the combined catalog, plus reusable
CLIP and DINO caches for 9,372 IDs under `web/clip/` and `web/dino/`.
`web/files.txt` is the complete pull manifest and is published last. Wait until
the uploader reports `Done.` before pulling.

To update a teammate's checkout after the upload completes:

```bash
npm install
node scripts/share-data.mjs pull
npm run dev
```

The deployed site does not read R2 dynamically. Its owner must deploy from this
branch (or merge this branch's viewer and routing changes first), then run `npm
run deploy` after pulling. Updating only `graph.json` from the older viewer
branch would not preserve all of the current route-ranking behavior. There is
no need to rerun preparation, embeddings or graph construction for this
handoff. `share-data.mjs push --merge --graph <file>` now supports a dry run,
merged manifests/catalogs, named graph snapshots, resumable uploads, and either
Wrangler or S3-compatible R2 credentials.

## Project Overview

Our goal is to create an interactive 360° panorama viewer that allows users to travel between geographically distant locations by continuously rotating their view.

Instead of navigating through geographically connected panoramas, we want to connect panoramas based on **visual similarity**. As the user rotates, we identify regions of different panoramas that look alike and blend between them. Ideally, users could start in one city and eventually reach another, passing through a sequence of visually coherent transitions.

The long-term goal is to build a graph of panoramas connected through visual similarity, allowing us to find paths between arbitrary starting and ending locations.

## Start here

Run all commands from the repository root (`worldwalk-viewer/`):

```bash
npm install
```

### Fastest: run the shared viewer

Download the prepared panoramas, embeddings and graph from Cloudflare R2, then
start the app:

```bash
node scripts/share-data.mjs pull
npm run dev
```

Open the URL printed by Vite, normally `http://localhost:5173`. The pull is
resumable: existing panorama JPEGs are not downloaded again. It does refresh
the shared `graph.json` and score files, so run it before—not in the middle
of—local graph experiments.

### Recommended branch result: quality + diverse streets

After the R2 pull, reproduce the graph that gave the best-looking seams in our
current qualitative tests:

```bash
# Reuses cached CLIP/DINO image embeddings; recalculates text scores and thumbnails.
npm run embed

# Technical filtering + GPS/DINO diversity + up to 10 scenic images per city.
npm run build-diverse

# Activate the named result and launch it.
npm run use-graph -- graph-r2-diverse.json
npm run dev
```

`npm run embed` should print `0 to embed` for CLIP and DINO after a complete R2
pull. Thumbnail regeneration can still take a few minutes. `npm run
build-diverse` is the slower graph search; it writes a named file and does not
replace the active graph while running.

### Switch graphs without rebuilding

Stop neither Vite nor the browser. Activate a named graph and hard-refresh the
page with `Ctrl+Shift+R`:

```bash
npm run use-graph -- graph-r2-diverse.json
npm run use-graph -- graph-r2-natural-baseline.json
npm run use-graph -- graph-r2-min-appeal-zero.json
```

Named graphs are generated local artifacts and may not exist in a fresh clone.
The diverse one is created by `npm run build-diverse`; commands for rebuilding
the two R2 comparison baselines are:

```bash
SELECTION_MODE=ordinary GRAPH_MODES=both \
  GRAPH_FILE=graph-r2-natural-baseline.json npm run build-graph

SELECTION_MODE=appeal MIN_APPEAL=0 GRAPH_MODES=both \
  GRAPH_FILE=graph-r2-min-appeal-zero.json npm run build-graph
```

`public/graph.json` is always the graph currently served by the viewer.

### What to compare

For several identical start/destination pairs, inspect:

- whether the transition seam follows compatible roads/buildings;
- whether routes repeatedly use the same panorama;
- how often plazas or landmarks dominate the journey;
- whether visual interest improves at the cost of geometric continuity.

The current qualitative result is that diverse selection produces the most
natural seams. This is not yet a formal user study.

### Download a broader downtown dataset locally

The original downloader samples around named landmarks. This branch also has a
resumable downtown-grid downloader that tops underrepresented existing cities
up to 50 raw panoramas and adds 32 new global cities. It stays within roughly
3 km of each downtown centre and requires full 4096 px panoramas. Selection
first prefers 150 m spacing and two images per sequence; where coverage cannot
fill the target it relaxes to 100 m/five and finally 60 m/eight. The later
GPS+DINO graph selection removes remaining redundancy. Add `--strict` to keep
only the first tier. For a deliberately large candidate pool, `--fill` uses
additional unique Mapillary IDs after the spatial/sequence tiers are exhausted;
the graph still selects its final diverse subset.

In Bash or WSL, paste the Mapillary token without saving it to a file or shell
history:

```bash
read -s -p "Mapillary token: " MAPILLARY_TOKEN; echo
export MAPILLARY_TOKEN
```

Discover candidates first; this makes API requests but downloads no images:

```bash
npm run download-downtown -- --discover
```

Review `data/mapillary/downtown-candidates.json`, then download exactly that
plan:

```bash
npm run download-downtown
```

Both commands are resumable and exact Mapillary IDs already in `panos.csv` are
skipped. Nothing is uploaded to R2. Useful narrower runs include:

```bash
# Only add the newly configured cities.
npm run download-downtown -- --discover --new-only

# Only top up selected cities.
npm run download-downtown -- --discover --cities "Shanghai,Cape Town,Dublin"

# Change the target or downtown radius.
npm run download-downtown -- --discover --target 60 --radius-km 4
```

After downloading, process only the new files and build a separately named
graph:

```bash
npm run prepare-data
npm run embed
GRAPH_FILE=graph-r2-diverse-v2.json npm run build-diverse
npm run use-graph -- graph-r2-diverse-v2.json
npm run dev
```

`prepare-data` and `embed` reuse existing output; only new panorama IDs require
CLIP-image and DINO image inference. Do not run `share-data.mjs push` until the
new local dataset and Cloudflare bucket size have been reviewed.

## Changes on this experimental branch

This branch starts from Yusuf's `panorama-viewer` commit `c315cc9` and keeps
the viewer, curved seams, colour correction, multiband blending, map interface,
CLIP retrieval and DINOv2 retrieval. It changes how panoramas are scored and
selected for the graph, how routes are varied, and adds isolated experiment
and evaluation tooling.

### Motivation

The original graph intentionally preferred famous landmarks, historic
buildings, plazas and other attractive scenes. That made some journeys look
impressive, but it also concentrated the graph and routes around visually
unique tourist locations. These locations often have weak counterparts in
other cities, so their selected seams could be less geometrically natural than
seams between ordinary roads.

The experiments on this branch produced three useful graph baselines:

| Graph | Selection | Observed behaviour |
| --- | --- | --- |
| Yusuf / appeal | CLIP appeal threshold, top 70 by appeal, landmark-aware routing | Attractive and tourist-heavy; repetitive plazas and occasional unusual seams |
| R2 natural baseline | Existing technical pixel filters, then a deterministic non-appeal cap | More ordinary streets, but no explicit quality or diversity objective |
| **R2 diverse (default)** | Technical CLIP filtering, GPS + DINO diversity, small scenic quota | **Best qualitative seams in our current experiments; more natural road transitions and fewer implausible plaza joins** |

The named graph JSON files are generated experiment artifacts and are not
intended to be committed. `public/graph.json` is the graph currently served by
the viewer.

### Separate technical quality from scenic appeal

`scripts/embed.mjs` no longer produces one score that mixes image defects with
tourist appeal. It now calculates two independent scores for each of the 12
perspective views:

- `quality`: clear, sharp, well-exposed and unobstructed versus blurry, dark,
  tunnel, indoor, vehicle-obstructed, masked or otherwise unusable;
- `scenic`: landmarks, monuments, historic architecture, squares and scenic
  streets versus ordinary roads, residential streets and other neutral scenes.

Ordinary roads, motorways, vegetation, narrow streets and car parks are not
technical failures. The panorama metadata stores `qualityViews`,
`scenicViews`, `quality`, `scenic`, `usableViews`, `bestQuality` and
`bestScenic`. Journeys initially face `bestQuality`, rather than automatically
facing the most touristy direction.

CLIP image-to-image embeddings remain part of seam retrieval. The text prompts
only calculate quality/scenic metadata; changing them reuses cached image
embeddings. If every panorama is already cached, `npm run embed` runs the CLIP
text encoder and local score/thumbnail processing but performs zero CLIP image
or DINOv2 image inference.

### Diversity-aware graph selection

`scripts/build-graph.mjs` supports three selection modes:

- `appeal`: Yusuf's original appeal threshold, appeal ranking and routing;
- `ordinary`: pixel-quality filtering with a stable cap that ignores appeal;
- `diverse`: the new technical-quality and diversity pipeline.

`diverse` is the default on this branch because it produced the best-looking
seams in our qualitative comparisons. The conclusion is based on visual
inspection rather than a formal user study; the two earlier modes remain
available for controlled comparisons with `SELECTION_MODE=appeal` and
`SELECTION_MODE=ordinary`.

In `diverse` mode, a panorama must pass the existing black-area, brightness,
sharpness and strip-contrast checks as well as the configurable CLIP technical
quality checks. The defaults are:

```text
MIN_QUALITY=0.35
MIN_USABLE_VIEWS=3
MAX_PER_CITY=70
SCENIC_PER_CITY=10
```

When a city exceeds 70 eligible panoramas:

1. Up to 10 scenic panoramas are selected from its strongest scenic pool,
   balancing scenic score with diversity rather than simply taking the top 10.
2. The remaining slots are filled greedily by distance from the already
   selected set.
3. Diversity is 50% geographic distance and 50% cosine distance between
   panorama-level descriptors averaged from the cached DINO seam descriptors.

This normally produces 60 diverse ordinary/road panoramas plus at most 10
varied scenic panoramas in a capped city. No DINO inference runs during graph
selection. If cached DINO descriptors are unavailable, selection falls back to
geographic diversity.

The city card may still use a scenic retained panorama, but landmark proximity
does not affect diverse graph membership or intermediate route selection.

### Near-best route variation

Yusuf's planner returned the single deterministic minimum-cost route and
"Another route" perturbed edge costs. `src/journey.js` now recovers the
distinct valid routes already present in the dynamic-programming result,
retains only routes within 5% of the cheapest valid route, and samples one at
random. It avoids immediately repeating the previous node sequence when an
alternative exists. Routes still cannot visit the same city twice.

For `diverse` graphs, route preferences are deliberately small:

```text
technical-quality penalty: at most 0.01 per stop
scenic penalty: at most 0.003, start and destination only
landmark-proximity bonus: none
```

For comparison, a typical seam cost is around `0.1`. Seam quality, geographic
path and turn waiting therefore dominate; scenic appeal only breaks close
endpoint ties. Legacy `appeal` graphs retain Yusuf's original route penalties,
and `ordinary` graphs use no quality or scenic route penalty.

### Reproducing the diverse R2 graph

The short reproducible workflow is:

```bash
npm run embed
npm run build-diverse
npm run use-graph -- graph-r2-diverse.json
```

`build-diverse` is a wrapper around the following explicit configuration:

```bash

SELECTION_MODE=diverse \
MIN_QUALITY=0.35 \
MIN_USABLE_VIEWS=3 \
SCENIC_PER_CITY=10 \
MAX_PER_CITY=70 \
GRAPH_MODES=both \
GRAPH_FILE=graph-r2-diverse.json \
npm run build-graph
```

`GRAPH_FILE` prevents an experiment from overwriting the active graph while it
is being built. `GRAPH_MODES=both` builds only the combined pixel + CLIP + DINO
search to reduce graph-build time; omit it to build all four comparison modes.

### Additional experiment tooling

- `WORLDWALK_PROFILE=<name>` isolates source data, prepared panoramas,
  embeddings and public output under `profiles/<name>/`.
- `scripts/import-local-panoramas.mjs` imports the separate city-wide dataset
  with hard links rather than copying image data.
- `scripts/retrieval-mode-gallery.mjs` compares pixel, CLIP, DINO and combined
  retrieval with seam-centred multiband previews.
- `scripts/panorama-catalog-gallery.mjs` creates a searchable contact sheet of
  every active panorama, including images excluded from the graph.
- `scripts/select-graph.mjs` switches named graphs inside an isolated profile.
- `PANORAMA_WIDTH`, `GRAPH_MODES`, `GRAPH_FILE`, `MAX_PER_CITY` and the
  selection thresholds are configurable without editing source files.

## Full data pipeline reference

1. `npm install`
2. Get the panoramas, one of:
   - `node scripts/share-data.mjs pull` downloads everything the viewer needs from our Cloudflare R2 bucket: the upright 4096 px panoramas, thumbnails, active and named graphs, and the CLIP/DINO caches. No account or token is needed, and you can skip straight to step 6. Add `--originals` to pull the separately published full-size originals.
   - `node scripts/download-mapillary.mjs --discover` then `node scripts/download-mapillary.mjs` collects 360° panoramas within a few hundred metres of the landmarks listed in `scripts/landmarks.mjs` (needs `MAPILLARY_TOKEN` in `secrets.env`; about 2,800 panoramas and 8 GB for roughly 160 landmarks in 59 cities). Each comes with a position, compass heading, camera rotation, landmark and contributor credit. Downloads add to what is already there.
3. `npm run prepare-data` builds upright 4096×2048 copies and thumbnails into `public/panos/`. Panoramas from tilted cameras are re-projected level using Mapillary's reconstructed camera rotation; ones tilted more than 25° are skipped.
4. `npm run embed` runs two pretrained models on the CPU over 12 perspective views of every panorama (about 440 MB fetched from Hugging Face the first time). CLIP (ViT-B/32) gives an embedding per view plus separate technical-quality and scenic scores. DINOv2 (ViT-S/14) gives a descriptor for each of 45 seam headings: the mean of its patch features inside the strip a seam there would cover.
5. `npm run build-graph` chooses panoramas according to `SELECTION_MODE` and, for every pair in different cities, finds the two headings at which they join best. A seam is scored on pixels (difference inside the strip the blend covers) plus content (how unlike the two sides are to a model). By default the search runs four times, with the content term off, from CLIP, from DINOv2 and from both, over the same panoramas. In each mode every panorama keeps its best seam to every other city. The result defaults to `public/graph.json`, or the name supplied through `GRAPH_FILE`.
6. `npm run dev` and open the printed URL.

### Publishing a merged R2 snapshot

Select the graph explicitly when publishing. The dry run reads the live R2
manifest and catalog, merges them with the local Mapillary data by panorama ID,
and verifies that every graph node has a panorama, thumbnail, CLIP embedding and
DINO embedding. It does not upload anything:

```bash
node scripts/share-data.mjs push --merge \
  --graph graph-r2-diverse-v3.json \
  --dry-run
```

After reviewing the counts, publish with the same command without
`--dry-run`:

```bash
node scripts/share-data.mjs push --merge \
  --graph graph-r2-diverse-v3.json
```

The selected file is uploaded as both `web/graph.json` and
`web/graphs/graph-r2-diverse-v3.json`. Existing R2 panorama keys and catalog
records are retained, while local metadata wins for duplicate panorama IDs.
CLIP and DINO caches are included. Data objects upload first and the
deduplicated `web/files.txt` manifest is replaced last, so interrupted uploads
cannot publish references to missing files.

For the team's S3-compatible R2 credentials, keep `CLOUDFLARE_TOKEN` in the
gitignored `secrets.env`, then configure the current shell. Use the access-key
ID and endpoint supplied by the bucket owner; do not commit either credential:

```bash
set -a
source secrets.env
set +a

export AWS_ACCESS_KEY_ID="<provided access-key ID>"
export AWS_SECRET_ACCESS_KEY="$(python3 -c 'import hashlib,os; print(hashlib.sha256(os.environ["CLOUDFLARE_TOKEN"].encode()).hexdigest())')"
export AWS_DEFAULT_REGION=auto
export R2_ENDPOINT="https://<account-id>.r2.cloudflarestorage.com"
```

When `R2_ENDPOINT` is set, `share-data.mjs` uploads through the AWS CLI. Test
read access without changing the bucket:

```bash
aws s3 cp s3://worldwalk-data/web/files.txt /tmp/worldwalk-r2-files.txt \
  --endpoint-url "$R2_ENDPOINT" \
  --only-show-errors
```

Without `R2_ENDPOINT`, the script falls back to Wrangler and its
`CLOUDFLARE_API_TOKEN` authentication.

### Local ordinary-street experiment

The panoramas downloaded by the `worldwalk/get_panos.py` experiment can be
tested without replacing the R2-backed viewer dataset. A named profile keeps
its source links, prepared images, embedding cache and graphs under
`profiles/ordinary/` (gitignored). Run these commands from the repository
root:

```bash
# Registers ../mapillary_data with hard links; it does not copy or modify the originals.
WORLDWALK_PROFILE=ordinary npm run import-local

# 2048 is enough for this retrieval experiment and avoids a needless upscale.
WORLDWALK_PROFILE=ordinary PANORAMA_WIDTH=2048 npm run prepare-data

# CPU-only and resumable. This is the slow step; completed embeddings stay on disk.
WORLDWALK_PROFILE=ordinary npm run embed

# Build only the combined pixel + CLIP + DINO mode to make the first test faster.
# Ordinary keeps black/dark/blur checks but removes CLIP appeal filtering,
# appeal-based city ranking and the route planner's landmark/appeal preference.
WORLDWALK_PROFILE=ordinary SELECTION_MODE=ordinary GRAPH_MODES=both \
  GRAPH_FILE=graph-ordinary.json npm run build-graph

# Control graph: the same images and cached embeddings with Yusuf's appeal filter.
WORLDWALK_PROFILE=ordinary SELECTION_MODE=appeal GRAPH_MODES=both \
  GRAPH_FILE=graph-appeal.json npm run build-graph
```

Choose which completed graph the viewer should load, then start it:

```bash
WORLDWALK_PROFILE=ordinary npm run select-graph -- ordinary  # or: appeal
WORLDWALK_PROFILE=ordinary npm run dev
```

The main `data/` and `public/` directories are unchanged. Rerunning the import
or embedding step resumes safely. The two graph builds reuse the same CLIP and
DINO embedding files.

### Retrieval-mode comparison gallery

An existing graph containing at least two retrieval modes can be compared
without recomputing embeddings. The gallery uses the best cross-city edge for
each query in each mode, renders both panoramas centred on their selected seam,
and applies the same five-level multiband blend. Scores are deliberately not
shown.

```bash
# Main/R2-backed graph; 30 queries by default.
npm run gallery-modes

# A named profile, after its graph has been selected as graph.json.
WORLDWALK_PROFILE=ordinary npm run gallery-modes -- --queries 30
```

Open `out/retrieval-modes-main/index.html` (or the corresponding profile name).
This reads the existing `graph.json` and panorama JPEGs only; it does not load
either neural network.

To inspect every panorama in the active R2 catalog, including images excluded
from the graph, generate the searchable panorama contact sheet:

```bash
npm run gallery-panoramas
```

Open `out/r2-panorama-gallery/index.html`. The page can filter by city,
landmark association, graph membership and CLIP appeal. Its previews show the
complete equirectangular images consistently and are generated incrementally;
rerunning the command only creates missing thumbnails and never runs a model.

### What you see

- **Planner.** Pick a start and a destination from the list or by clicking cities on the globe. The route is planned in the browser the moment both are chosen (`src/journey.js`): it samples a valid route within 5% of the cheapest route for the preferred trip length, paying for seam cost, wandering off the direct line and long waits inside a stop. Diverse graphs add only the small technical and endpoint scenic terms documented above. "Match streets by" switches between the available seam searches. "Another route" avoids the immediately previous near-best route when an alternative exists; "Surprise me" picks the cities. `?from=Paris&to=Kyoto` in the address opens straight into a trip.
- **Journey.** Rotation is unwrapped: keep turning right and each seam carries you to the next stop. The chip above the itinerary says how many degrees are left and where they lead. The title shows the landmark, the city, the local time, the time difference from where you started and the distance so far.
- **Seams.** Blending is multi-band, computed in the shader from the texture mip chain. When both panoramas of a seam have loaded, `src/seam.js` bends the cut along the path where the two differ least (a dynamic-programming seam within ±18° of the planned heading) and matches their colour near the join.
- **Maps** (optional, need `VITE_MAPBOX_TOKEN=...` in `secrets.env`). The globe shows the planned route, the part flown and a plane on the leg in progress; the city map sits low over the current place in 3D and flies to the next as a seam crosses the view.
- **Looks.** `L` cycles colour grades (Film, Natural, Golden hour, Postcard, Noir, Neon).
- **Keys.** `←` `→` turn, `N` / `P` turn to the next or previous seam, `Space` auto-turn, `T` the tuning drawer (blend mode and width, curved seams, colour matching, light sweep, seam overlay).

`npm run deploy` builds a copy with only the graph's panoramas and publishes it to Cloudflare Pages; it uses `VITE_MAPBOX_TOKEN_DEPLOY` (a token restricted to the site's address), never the local token.

## Current Progress

I have started experimenting with the **Mapillary Metropolis dataset**, which contains 360° equirectangular panoramas (8000 × 4000 pixels), as well as the original directional camera images (front, back, left, and right).

These directional images are particularly useful because we want to compare **local regions of panoramas**, rather than entire 360° images. We can extract DINOv2 embeddings from the directional views, find visually similar regions in other panoramas, and use those regions as potential transition points.

I initial experiments suggest that even simple alpha blending can produce reasonably convincing transitions between some panoramas.

However, Mapillary Metropolis is a relatively controlled dataset: the images were captured in the same city, using the same camera setup, with similar calibration, horizon alignment, and often similar lighting conditions. This makes blending considerably easier than it might be with images from different sources. And still not perfect.

We therefore need to determine how well our approach generalizes beyond this dataset.

## Next Steps

### 1. Expand the Dataset

**Priority: High**

Our first priority is to acquire panoramas from different locations, cameras, and environmental conditions.

We should investigate:

- Downloading additional 360° panoramas through the Mapillary API.
- Combining images from different sources into a consistent dataset.
- Understanding image resolution, camera orientation, licensing, and metadata availability.

The goal is not necessarily to collect a huge dataset immediately, but to create a small, diverse collection that challenges our current blending approach.

We should test whether panoramas from different datasets can be matched and blended convincingly.

### 2. Improve Panorama Blending

**Priority: High**

Simple alpha blending has shown promising initial results, but we should investigate whether more advanced methods improve visual continuity.

Potential approaches include:

- **Laplacian pyramid blending:** Blend images at multiple spatial frequencies to reduce visible seams.
- **Geometric alignment:** Align matching structures before blending, potentially using feature matching and homographies.&#x20;
- **Color and exposure correction:** Reduce differences in brightness, contrast, and color temperature.
- **Horizon alignment:** Detect and align horizon positions, particularly when combining images from different cameras. Pretty useful if you wanna blend at the level of the road, usually the road is just straight to once horizon is aligned, the blending region being the road could be pretty efficient
- **Optical flow:** Explore whether local warping can improve transitions between similar but not perfectly aligned scenes.

We should compare methods on the same image pairs and evaluate which ones produce the most convincing transitions.

An important distinction is that we do not need two entire panoramas to look alike. We primarily need the regions visible during the transition to be compatible. Thats why trying on many different pairs could be a good idea.

### 3. Evaluate Visual Similarity Retrieval

**Priority: High**

We plan to use pretrained DINOv2 embeddings to identify visually similar directional views across panoramas.

The current approach is to extract embeddings from the front, back, left, and right camera images and use cosine similarity to retrieve nearest neighbors.

However, we need to investigate whether DINOv2 similarity actually predicts **blend quality**.

Two images can be semantically similar without being geometrically compatible. For example, two images of streets might contain the same objects but have very different perspectives or horizon positions.

Possible improvements include:

- Comparing DINOv2 embeddings with other visual similarity methods.
- Extracting more than four directional views per panorama.
- Using overlapping perspective crops.
- Combining embedding similarity with geometric or structural similarity.
- Reranking nearest neighbors based on expected blending quality.

### 4. Build a Panorama Similarity Graph

**Priority: Medium — after validating retrieval and blending**

In my opinion, we eventually want to represent the panorama collection as a graph. Maybe there could be different ideas.&#x20;

Each panorama would be a node, with edges connecting panoramas that contain visually compatible regions.

A first implementation could connect each panorama to its 20 nearest neighbors, no matter what viewing directions. &#x20;

The number 20 should be treated as a tunable parameter.

Edges should store more information than similarity scores, potentially including:

- The matching viewing directions in both panoramas.
- Visual similarity scores.
- Estimated transition quality.&#x20;
- The rotation required to reach the transition region.

We can then explore graph search algorithms to find visually coherent paths between selected starting and ending panoramas.

An important consideration is that the shortest path might not produce the smoothest experience. We may need to optimize for transition quality, path length, or a combination of both. But if we can do that and find a good way to give a weight to the edgesa, then using A\* or another search algorithm&#x20;

### 5. Integrate Transitions into an Interactive Viewer

**Priority: Medium — once we have reliable transitions**

The final system should display panoramas in an interactive 360° viewer.

The user would select a starting panorama and a destination, then rotate their view to progress through intermediate panoramas.

Transitions would occur when the user reaches a visually compatible region.

A successful transition should preserve the user's sense of continuous rotation while changing the underlying panorama.

The viewer should eventually support cumulative rotations beyond 360°, allowing users to move through multiple panoramas without an obvious reset.

## Questions We Still Need to Answer

- How well does blending work between panoramas captured by different cameras or in different cities?
- Are four directional views sufficient, or do we need more overlapping crops?
- Is DINOv2 similarity a reliable predictor of blending quality?
- Which blending methods provide the best tradeoff between quality and computational cost?
- How should we handle differences in horizon alignment, exposure, and camera orientation?
- Should graph nodes represent entire panoramas or panorama–viewing-direction pairs?
- How do we determine when a transition should occur during rotation?
- How do we evaluate the quality of a full sequence of transitions, rather than individual image pairs?

## Immediate Goal

Before building the complete graph and viewer, we should aim to demonstrate **convincing transitions between panoramas from different sources**.

If we can reliably identify and blend visually compatible regions from a diverse collection of panoramas, we will have validated the central idea of the project and can focus on scaling it into an interactive experience.
