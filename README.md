# worldwalk

## Project Overview

Our goal is to create an interactive 360° panorama viewer that allows users to travel between geographically distant locations by continuously rotating their view.

Instead of navigating through geographically connected panoramas, we want to connect panoramas based on **visual similarity**. As the user rotates, we identify regions of different panoramas that look alike and blend between them. Ideally, users could start in one city and eventually reach another, passing through a sequence of visually coherent transitions.

The long-term goal is to build a graph of panoramas connected through visual similarity, allowing us to find paths between arbitrary starting and ending locations.

## Running the Viewer

1. `npm install`
2. Get the panoramas, one of:
   - `node scripts/share-data.mjs pull` downloads everything the viewer needs from our Cloudflare R2 bucket: the upright 4096 px panoramas, thumbnails, `graph.json` and the CLIP data (about 4.4 GB). No account or token needed, and you can skip straight to step 6. Add `--originals` for the full-size originals of the first 1,200 panoramas instead. `push` uploads; it needs `wrangler login` on the account that owns the bucket and refuses to take the bucket past 9 GB (the free tier is 10).
   - `node scripts/download-mapillary.mjs --discover` then `node scripts/download-mapillary.mjs` collects 360° panoramas within a few hundred metres of the landmarks listed in `scripts/landmarks.mjs` (needs `MAPILLARY_TOKEN` in `secrets.env`; about 2,800 panoramas and 8 GB for roughly 160 landmarks in 59 cities). Each comes with a position, compass heading, camera rotation, landmark and contributor credit. Downloads add to what is already there.
3. `npm run prepare-data` builds upright 4096×2048 copies and thumbnails into `public/panos/`. Panoramas from tilted cameras are re-projected level using Mapillary's reconstructed camera rotation; ones tilted more than 25° are skipped.
4. `npm run embed` runs two pretrained models on the CPU over 12 perspective views of every panorama (about 440 MB fetched from Hugging Face the first time). CLIP (ViT-B/32) gives an embedding per view and an appeal score: how much more a view resembles phrases such as "a famous landmark" than phrases such as "the roof of a car" (the phrases are at the top of `scripts/embed.mjs`). DINOv2 (ViT-S/14) gives a descriptor for each of 45 seam headings: the mean of its patch features inside the strip a seam there would cover.
5. `npm run build-graph` chooses the panoramas (not black, dark or blurred; appealing; at most 70 per city) and, for every pair in different cities, finds the two headings at which they join best. A seam is scored on pixels (difference inside the strip the blend covers) plus content (how unlike the two sides are to a model). The search runs four times, with the content term off, from CLIP, from DINOv2 and from both, over the same panoramas, and prints how often the modes agree. In each mode every panorama keeps its best seam to every other city. The result is `public/graph.json`.
6. `npm run dev` and open the printed URL.

### Local ordinary-street experiment

The panoramas downloaded by the `worldwalk/get_panos.py` experiment can be
tested without replacing the R2-backed viewer dataset. A named profile keeps
its source links, prepared images, embedding cache and graphs under
`profiles/ordinary/` (gitignored). Run these commands from WSL in this
repository:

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

- **Planner.** Pick a start and a destination from the list or by clicking cities on the globe. The route is planned in the browser the moment both are chosen (`src/journey.js`): the cheapest chain of seams with a number of stops that grows with the distance, paying for seam cost, dull stops, wandering off the direct line, and long waits inside a stop. "Match streets by" switches between the four sets of seams (also in the tuning drawer, where it re-plans the trip you are on; `&search=dino` in a link). "Another route" plans again with the costs shaken; "Surprise me" picks the cities. `?from=Paris&to=Kyoto` in the address opens straight into a trip.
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
