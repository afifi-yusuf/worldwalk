# WorldWalk

WorldWalk explores an interactive 360° experience where rotating through one
panorama can transition the viewer into a geographically distant panorama.
Geographic continuity is unnecessary. The transition should instead preserve
visual continuity through similar viewing directions, road geometry, horizon
position, building placement, and overall scene composition.

The intended experience can chain several locations. A user begins in panorama
A, rotates toward a compatible region, crosses a blended transition into
panorama B, and continues rotating from the new location.

## Current branch

This branch contains the first feasibility experiment. It tests whether
pretrained DINOv2-Small embeddings can retrieve visually compatible directional
views from different panoramas using CPU inference.

The implemented workflow is

1. Load a small manifest of matched equirectangular and directional images.
2. Embed the front, back, left, and right views independently with
   `dinov2_vits14`.
3. Cache normalized embeddings on disk.
4. Rank views from other panoramas by cosine similarity.
5. Generate an HTML gallery for qualitative inspection.
6. Create a simple spatial alpha blend for manually selected image pairs.

The experiment uses 75 panorama groups. Each group contains one 8000 × 4000
equirectangular image and four 1024 × 1024 directional views, giving 375 images
in the subset and 300 images used for DINOv2 retrieval.

The second experiment downloads 100 Mapillary panoramas across 10 cities,
renders six perspective views from each panorama, and performs cross-city
retrieval over all 600 views.

## Current findings

DINOv2 frequently retrieves scenes with similar content and broad composition.
Some neighbors share road direction, horizon height, or building layout. Other
high-scoring neighbors would still produce a weak transition because their
geometry, foreground objects, or perspective differ too much.

The embeddings therefore work as a candidate generator. Blendability needs a
separate visual or geometric evaluation. The current gallery is designed for
that qualitative screening.

The directional views and equirectangular images share a filename identifier.
This establishes their dataset association. Their exact geometric alignment
remains unverified, and the directional views may come from separate physical
cameras. Establishing the directional-camera yaw inside the corresponding
equirectangular panorama is the next important calibration step.

## Example outputs

The retrieval gallery places each query beside its five closest views from
distinct panoramas and a random comparison. These examples show that the
nearest neighbors often preserve facade structure, street orientation, or
overall road composition more closely than the random image.

![Example DINOv2 nearest-neighbor gallery](out/example_knn.png)

Two manually selected pairs produce relatively coherent spatial blends. Their
large-scale road, horizon, and skyline arrangements are compatible enough to
make the transition readable. Ghosted buildings, trees, poles, and vehicles
remain visible because the current baseline performs no geometric alignment.

| Front-view pair, right to left | Left-view pair, left to right |
| --- | --- |
| ![Right-to-left blend between two front views](out/CVn4I69pfsFvTHO3hyaKYQ-front__to__iKSrm3vl34nes5kWrCBT5A-front__right-to-left.png) | ![Left-to-right blend between two left views](out/bXJhBHVw0wTrincrK4y7dA-left__to__dWIqH6LvcJ9KAoGf9FUv-A-left__left-to-right.png) |
| `CVn4I69pfsFvTHO3hyaKYQ` → `iKSrm3vl34nes5kWrCBT5A` | `bXJhBHVw0wTrincrK4y7dA` → `dWIqH6LvcJ9KAoGf9FUv-A` |

### Cross-city Mapillary retrieval

The completed Mapillary experiment contains 10 panoramas from each of 10
cities. DINOv2 embeddings were computed for all 600 rendered views. The final
gallery contains 600 queries and 3,000 verified nearest neighbors, with every
neighbor restricted to a different city and one retained view per destination
panorama.

![Cross-city DINOv2 nearest-neighbor examples](out/knn_diff_places.png)

The screenshot illustrates both promising structural matches and difficult
cases. Cross-city filtering prevents nearby imagery from the query collection
from dominating the results, while cosine scores remain useful for ranking
candidates rather than guaranteeing a clean transition.

## Dataset layout

The complete dataset is approximately 70 GB and remains outside the repository.
This local experiment expects a subset beside the `worldwalk` repository.

```text
group_proj/
├── panorama_subset/
│   ├── manifest.csv
│   ├── CAM_EQUIRECTANGULAR/
│   ├── CAM_FRONT/
│   ├── CAM_BACK/
│   ├── CAM_LEFT/
│   └── CAM_RIGHT/
└── worldwalk/
    ├── retrieve.py
    ├── blend_views.py
    └── README.md
```

Each manifest row represents one panorama group.

```csv
panorama_id,CAM_EQUIRECTANGULAR,CAM_BACK,CAM_FRONT,CAM_LEFT,CAM_RIGHT
```

Paths in the manifest are relative to the manifest file. The subset and
generated outputs are local data and are not intended to be committed to Git.

## Image metadata

An inspection of all 375 subset JPEGs found no EXIF, GPS, capture-time,
camera-model, comment, or XMP metadata. The downloaded dataset also contains no
JSON or CSV metadata sidecars. Filesystem timestamps describe downloading or
copying and should not be interpreted as capture times.

Future Mapillary API downloads should save the API response alongside every
image. Useful fields include the image ID, coordinates, capture time, compass
angle, camera type, sequence ID, and image dimensions. A downloaded JPEG may
still omit those values even when the API response includes them.

## Repository files

| File | Purpose |
| --- | --- |
| `get_panos.py` | Download geographically diverse Mapillary panoramas, preserve metadata, and render perspective views |
| `get_panos_test.py` | Diagnose Mapillary bbox failures using progressively smaller read-only search probes |
| `retrieve_mapillary.py` | Embed rendered Mapillary views and retrieve neighbors exclusively from other cities |
| `retrieve.py` | CPU DINOv2 embedding, caching, nearest-neighbor retrieval, and HTML gallery generation |
| `blend_gallery.py` | Generate automatic KNN blend variants and an inspection panel |
| `blend_gallery_mapillary.py` | Generate cross-city Mapillary KNN blend variants and an inspection panel |
| `blend_views.py` | Static left-to-right or right-to-left spatial alpha blend between two selected directional views |
| `.gitignore` | Excludes generated retrieval and blend outputs |

## Planned experiments

1. Label several retrieved pairs as promising, borderline, or unsuitable.
2. Match each directional camera image to a yaw angle in its equirectangular
   panorama.
3. Extract rectilinear views from two full panoramas at the matched directions.
4. Compare the current spatial alpha blend with simple geometric alignment.
5. Extend a successful local transition across the two equirectangular
   panoramas and test it during continuous viewer rotation.

The current blend deliberately exposes doubled edges, horizon shifts, and
perspective disagreement. Those artifacts help determine whether alignment or
more advanced warping is needed before building the interactive viewer.

## Detailed usage

### WSL environment

Run commands from the `worldwalk` directory. The experiment uses CPU-only
PyTorch and works without a GPU.

With [uv](https://docs.astral.sh/uv/) available, create an environment in the
Linux home directory and install the dependencies.

```bash
uv venv ~/.venvs/worldwalk
uv pip install --python ~/.venvs/worldwalk/bin/python --torch-backend cpu torch torchvision Pillow numpy requests
```

Activate an existing environment with

```bash
source ~/.venvs/worldwalk/bin/activate
```

When the repository remains on the Windows drive, its WSL path is

```bash
cd /mnt/c/Users/fabie/Desktop/UNI/Berkeley/_courses/CS_280A/group_proj/worldwalk
```

### Mapillary panorama collection

Set a Mapillary access token in WSL and run

```bash
export MAPILLARY_TOKEN="your-token"
python get_panos.py
```

The default collection searches up to 50 cities across North America, South
America, Europe, Africa, Asia, and Oceania. It collects at most 25 panoramas
per city and stops once it reaches 1,000 panoramas globally. The extra cities
act as fallbacks when Mapillary has sparse panorama coverage or an API request
fails. Within each city it prefers different Mapillary sequences and uses
geographic farthest-point sampling. Existing panoramas count toward the city
and global progress, so rerunning the command resumes rather than starting
over.

New panoramas use `thumb_2048_url` by default because that rendition is
adequate for the 512-pixel retrieval views and makes a 1,000-panorama
collection much smaller. Pass `--image-quality original` when full-resolution
source panoramas are required; either mode falls back to the other rendition
if necessary.
Madison and Miami use 2×2 search grids, while Denver and New Orleans use
conservative 4×4 grids. Diagnostic results showed that Washington DC, Seattle,
and Montreal require smaller 8×8-sized tiles. Toronto, Barcelona, and Amsterdam
also begin with 8×8 grids because they are likely to have dense urban imagery.
The collector probes at most twelve geographically spread tiles from each grid
and stops early after finding enough candidates, so it does not query every
tile. Each tile is attempted once. A failed city is reported and skipped so
the remaining collections can continue. Full image metadata is requested only
after a candidate has been selected.

When a new city repeatedly returns HTTP 500 errors, probe smaller bbox sizes
without downloading data:

```bash
python get_panos_test.py --cities washington_dc seattle montreal
```

Data is stored beside the repository under `../mapillary_data/`. Every city
has a `collection.json`, panorama and view JSONL manifests, downloaded panorama
files, and six 512 × 512 perspective views rendered at 60-degree yaw intervals.

```text
mapillary_data/
└── madison/
    ├── collection.json
    ├── metadata/
    │   ├── panoramas.jsonl
    │   └── views.jsonl
    └── panoramas/
        └── <image-id>/
            ├── panorama.jpg
            └── rendered_views/
                ├── yaw_000_pitch_+00_fov_090.jpg
                └── ...
```

The downloader is resumable. Existing panoramas and rendered views are reused.
Change the collection size or view sampling with

```bash
python get_panos.py --per-city 5 --view-count 12 --view-size 512
```

### Directional-view retrieval

The default manifest is `../panorama_subset/manifest.csv`. Override it with
`--manifest PATH` when using another subset.

Run the full 75-panorama experiment with

```bash
python retrieve.py
```

Run a smaller smoke experiment on eight panoramas and 32 directional views with

```bash
python retrieve.py --limit-panoramas 8 --output retrieval_output/smoke
```

The output directory contains

- `gallery.html` with each query, its nearest matches, and a random comparison
- `thumbnails/` with browser-friendly inspection images
- `embedding_store.pt` with normalized embeddings indexed by view fingerprint

The nearest-neighbor search excludes views from the query panorama and keeps
only the strongest view from each destination panorama. Repeating a run with
the same images and output directory loads embeddings from disk. When images
are added or modified, only those missing or changed views are passed through
DINOv2; unchanged views are reused. Progress is checkpointed every 100 new
views so an interrupted CPU run loses at most a small amount of work. Changing
`--top-k` can therefore regenerate the gallery without another model inference
pass. Older `embeddings-<key>.pt` files use the previous all-or-nothing cache
format and are not imported into the incremental store.

### Cross-city Mapillary retrieval

Embed all rendered views under `../mapillary_data/` and generate a gallery
whose neighbors always come from another city with

```bash
python retrieve_mapillary.py
```

The current collection contains 6,000 registered views from 1,000 downloaded
panoramas. The default run embeds every view and writes a separate incremental
store and gallery under `mapillary_retrieval_output/`.
Nearest neighbors from the query city are excluded, and only the strongest
view from each destination panorama is retained. Every gallery caption includes
the city, panorama ID, yaw, pitch, field of view, rank, and cosine score.

For a smaller gallery while retaining embeddings for every view, use

```bash
python retrieve_mapillary.py --query-count 50
```

### Local vertical-band retrieval

The local retrieval experiment performs one DINOv2 forward pass per view and
caches both the global CLS descriptor and spatial patch-token descriptors. The
16 x 16 patch grid is pooled into 14 overlapping, full-height vertical bands,
each three tokens wide (18.75% of the image). Global similarity first retains
100 cross-city panorama candidates; the strongest vertical-band match then
reranks those candidates using 0.4 global and 0.6 local similarity.

Run 100 fixed queries in the background with

```bash
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 nice -n 10 \
python -u retrieve_mapillary_local.py \
  --batch-size 4 \
  --query-count 100 \
  2>&1 | tee -a local_embedding_1000.log
```

This writes `mapillary_local_retrieval_output/spatial_embedding_store_w3_s1.pt`
and `mapillary_local_retrieval_output/gallery.html`. The spatial store is
incremental and checkpoints every 100 new views. Band descriptors are stored
as float16 to limit disk usage. The gallery outlines the best-matching query
and neighbor bands in orange and reports global, local, and combined scores.
The existing global embedding store and galleries are not modified.

Generate spatial blend variants for 10 high-confidence, city-balanced
Mapillary queries and their five cross-city neighbors with

```bash
python blend_gallery_mapillary.py
```

The command reuses the Mapillary embedding cache and chooses the view in each
city with the strongest cross-city cosine match. It writes 150 previews plus
`mapillary_blend_gallery_output/index.html`.

### Automatic KNN blend gallery

Generate a comparison panel for 10 deterministic query views, their five
nearest neighbors, and three spatial blend widths with

```bash
python blend_gallery.py
```

The script reuses the full embedding cache in `retrieval_output/` and writes
`blend_gallery_output/index.html`. Its default panel contains 150 blend
previews from widths `0.15`, `0.35`, and `0.60`. Every row includes the
query, neighbor rank, cosine similarity, panorama IDs, camera directions, and
blend settings.

Change the experiment size or blend settings with

```bash
python blend_gallery.py \
  --query-count 20 \
  --top-k 3 \
  --blend-widths 0.10 0.25 0.50 \
  --direction right-to-left
```

### Spatial blend of a selected pair

After selecting a pair in the gallery, create a spatial transition from the
source view on the left to the destination view on the right.

```bash
python blend_views.py \
  --from-id sOMkVd4gS__yRybgpPnr3w --from-camera front \
  --to-id 1oesyRBlHDIU3S490MhqVw --to-camera right \
  --direction left-to-right
```

Reverse the transition with

```bash
--direction right-to-left
```

The default transition band spans the middle 35 percent of the image. Adjust
its width and position with

```bash
--blend-width 0.2 --center 0.7
```

The script writes a full-resolution PNG under `blend_output/`. Add
`--width 960` for a smaller inspection image. Camera values are `front`,
`back`, `left`, and `right`.

Panorama IDs beginning with a hyphen require the equals form.

```bash
--from-id=-8KpdkziAYlDdaBsk5nhCg
```
