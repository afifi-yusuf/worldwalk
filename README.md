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
| `retrieve.py` | CPU DINOv2 embedding, caching, nearest-neighbor retrieval, and HTML gallery generation |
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
uv pip install --python ~/.venvs/worldwalk/bin/python --torch-backend cpu torch torchvision Pillow
```

Activate an existing environment with

```bash
source ~/.venvs/worldwalk/bin/activate
```

When the repository remains on the Windows drive, its WSL path is

```bash
cd /mnt/c/Users/fabie/Desktop/UNI/Berkeley/_courses/CS_280A/group_proj/worldwalk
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
- `embeddings-<key>.pt` with normalized embeddings and associated metadata

The nearest-neighbor search excludes views from the query panorama and keeps
only the strongest view from each destination panorama. Repeating a run with
the same images and output directory loads the embedding cache from disk.
Changing `--top-k` can therefore regenerate the gallery without another model
inference pass.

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
