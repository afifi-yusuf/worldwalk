# worldwalk

## Project Overview

Our goal is to create an interactive 360° panorama viewer that allows users to travel between geographically distant locations by continuously rotating their view.

Instead of navigating through geographically connected panoramas, we want to connect panoramas based on **visual similarity**. As the user rotates, we identify regions of different panoramas that look alike and blend between them. Ideally, users could start in one city and eventually reach another, passing through a sequence of visually coherent transitions.

The long-term goal is to build a graph of panoramas connected through visual similarity, allowing us to find paths between arbitrary starting and ending locations.

## Running the Viewer Prototype

1. Unzip the `panorama_subset` dataset into `data/` so that `data/panorama_subset/manifest.csv` exists.
2. `npm install`
   - Optional: `node scripts/download-mapillary.mjs --discover` then `node scripts/download-mapillary.mjs` adds 360° panoramas from other cities (needs `MAPILLARY_TOKEN` in `secrets.env`; about 3 GB for 12 cities x 100). These come with real positions, compass headings and contributor credits.
3. `npm run prepare-data` builds 4096×2048 copies and thumbnails into `public/panos/`.
4. `npm run build-route` searches every pair of panoramas for the headings at which they agree best and writes the matched route to `public/route.json`.
5. `npm run dev` and open the printed URL.

Rotation is unwrapped: every N degrees of turning shows the next panorama in the sequence, and the seam between two panoramas sits at a fixed heading with an adjustable blend band. With a matched route, each seam joins the two headings that `build-route` found for that pair, so every stop has its own rotation and seams are unevenly spaced; without one (or with "Manifest order" selected in the tuning drawer) the sequence is the manifest order with evenly spaced seams. The route ribbon along the bottom slides as you turn; click a stop to turn to it. `build-route` leaves out panoramas that are tilted more than 8°, partly black or dark, and never joins two that are under 0.5 km apart. Press `N` / `P` to turn straight to the next or previous seam when reviewing. Press `T` for the tuning drawer (blend mode, degrees per stop, blend width, seam direction, seam overlay) and `Space` for auto-turn. Blending defaults to a multi-band blend computed in the shader from the texture mip chain, with a plain fade available for comparison.

The Mapbox map is optional. It sits low over the current place in 3D, turned the way you are looking, and flies along the great circle to the next place as a seam crosses the view. It turns on when `secrets.env` contains `VITE_MAPBOX_TOKEN=...`. Positions come from `data/panorama_subset/positions.csv` (`panorama_id,lat,lon,heading`) when `prepare-data` runs; until that file exists, `prepare-data` assigns made-up positions spread over a few world cities and the globe is labelled "Placeholder positions".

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
