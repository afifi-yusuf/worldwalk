import argparse
import csv
import hashlib
import html
import json
import random
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import torch
from PIL import Image, ImageOps
from torchvision import transforms


REPO = Path(__file__).resolve().parent
CAMERAS = ("CAM_FRONT", "CAM_BACK", "CAM_LEFT", "CAM_RIGHT")
MODEL = "dinov2_vits14"
MODEL_REPO = "facebookresearch/dinov2:7764ea0f912e53c92e82eb78a2a1631e92725fc8"
INPUT_SIZE = 224
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
PREPROCESS = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])


@dataclass(frozen=True)
class View:
    panorama_id: str
    camera: str
    relative_path: str
    path: Path


def read_views(manifest, limit):
    with manifest.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        required = {"panorama_id", *CAMERAS}
        missing = required.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Missing manifest columns: {', '.join(sorted(missing))}")

        views = []
        seen = set()
        for row in reader:
            if limit is not None and len(seen) == limit:
                break
            panorama_id = (row["panorama_id"] or "").strip()
            if not panorama_id or panorama_id in seen:
                raise ValueError(f"Missing or repeated panorama ID on manifest line {reader.line_num}")
            seen.add(panorama_id)
            for camera in CAMERAS:
                relative_path = row[camera]
                if not relative_path:
                    raise ValueError(f"Missing {camera} path on manifest line {reader.line_num}")
                path = manifest.parent / relative_path
                if not path.is_file():
                    raise FileNotFoundError(path)
                views.append(View(panorama_id, camera, relative_path, path))
    if len(seen) < 2:
        raise ValueError("Retrieval needs at least two distinct panoramas.")
    return views


def read_image(path):
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def image_tensor(path):
    # Preserve field of view and aspect ratio. The padding maps to near zero.
    image = ImageOps.pad(
        read_image(path),
        (INPUT_SIZE, INPUT_SIZE),
        method=Image.Resampling.BICUBIC,
        color=tuple(round(channel * 255) for channel in MEAN),
    )
    return PREPROCESS(image)


def get_embeddings(views, output, batch_size):
    metadata = []
    for view in views:
        info = view.path.stat()
        metadata.append({
            "panorama_id": view.panorama_id,
            "camera": view.camera,
            "path": view.relative_path,
            "source": str(view.path),
            "size": info.st_size,
            "modified_ns": info.st_mtime_ns,
        })
    cache_info = {
        "model": MODEL,
        "model_repo": MODEL_REPO,
        "input_size": INPUT_SIZE,
        "preprocessing": "exif-rgb-bicubic-mean-pad-imagenet-v1",
        "views": metadata,
    }
    cache_key = hashlib.sha256(json.dumps(cache_info, sort_keys=True).encode()).hexdigest()
    cache = output / f"embeddings-{cache_key[:16]}.pt"
    if cache.is_file():
        print(f"Using cached embeddings from {cache}", flush=True)
        return torch.load(cache, map_location="cpu", weights_only=True)["embeddings"]

    model = torch.hub.load(MODEL_REPO, MODEL, trust_repo=True, skip_validation=True)
    model = model.to(device="cpu", dtype=torch.float32).eval()
    batches = []
    start = perf_counter()
    with torch.inference_mode():
        for offset in range(0, len(views), batch_size):
            batch = views[offset:offset + batch_size]
            inputs = torch.stack([image_tensor(view.path) for view in batch])
            batches.append(torch.nn.functional.normalize(model(inputs), dim=1))
            done = offset + len(batch)
            print(f"Embedded {done}/{len(views)} views in {perf_counter() - start:.1f}s", flush=True)
    embeddings = torch.cat(batches)
    with NamedTemporaryFile(dir=output, suffix=".pt", delete=False) as file:
        temp_path = Path(file.name)
    try:
        torch.save({**cache_info, "embeddings": embeddings}, temp_path)
        temp_path.replace(cache)
    finally:
        temp_path.unlink(missing_ok=True)
    print(f"Saved embeddings to {cache}", flush=True)
    return embeddings


def find_matches(views, embeddings, top_k):
    # The embeddings are L2-normalized, so the dot products are cosine scores.
    scores = embeddings @ embeddings.T
    rng = random.Random(280)
    for query_index, query in enumerate(views):
        seen = {query.panorama_id}
        matches = []
        ranked_indices = scores[query_index].argsort(descending=True, stable=True).tolist()
        for index in ranked_indices:
            panorama_id = views[index].panorama_id
            if panorama_id in seen:
                continue
            seen.add(panorama_id)
            matches.append((index, scores[query_index, index].item()))
            if len(matches) == top_k:
                break

        # Sample a panorama uniformly, then sample one of its views.
        comparison_ids = sorted({view.panorama_id for view in views}.difference(seen))
        comparison = None
        if comparison_ids:
            panorama_id = rng.choice(comparison_ids)
            index = rng.choice([i for i, view in enumerate(views) if view.panorama_id == panorama_id])
            comparison = (index, scores[query_index, index].item())
        yield matches, comparison


def write_gallery(views, results, output):
    thumbnails = output / "thumbnails"
    thumbnails.mkdir(exist_ok=True)
    for index, view in enumerate(views):
        image = read_image(view.path)
        image.thumbnail((480, 360), Image.Resampling.LANCZOS)
        image.save(thumbnails / f"{index}.jpg", quality=86)

    def card(index, label):
        view = views[index]
        caption = html.escape(f"{view.camera.removeprefix('CAM_').title()} · {view.panorama_id}")
        return (
            f'<figure><a href="thumbnails/{index}.jpg">'
            f'<img src="thumbnails/{index}.jpg" loading="lazy" alt="{caption}"></a>'
            f'<figcaption><strong>{label}</strong><br>{caption}</figcaption></figure>'
        )

    gallery = output / "gallery.html"
    with gallery.open("w", encoding="utf-8") as file:
        file.write("""<!doctype html>
<html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Panorama view retrieval</title>
<style>
body { font: 15px system-ui, sans-serif; margin: 1.5rem; }
section { border-top: 1px solid #bbb; padding: 1rem 0; }
.views { display: grid; grid-template-columns: repeat(auto-fit, minmax(155px, 1fr)); gap: 12px; }
figure { margin: 0; overflow-wrap: anywhere; }
img { width: 100%; height: 155px; object-fit: contain; background: #eee; }
</style>
<h1>Panorama view retrieval</h1>
<p>Each match comes from a different panorama. Scores are cosine similarities.
Use the random comparison to assess road direction, horizon height, and building placement.</p>
""")
        for query_index, (matches, comparison) in enumerate(results):
            file.write(f'<section aria-label="Query {query_index + 1}"><div class="views">')
            file.write(card(query_index, "Query"))
            for rank, (index, score) in enumerate(matches, start=1):
                file.write(card(index, f"Match {rank} · {score:.3f}"))
            if comparison is not None:
                index, score = comparison
                file.write(card(index, f"Random · {score:.3f}"))
            file.write("</div></section>\n")
        file.write("</html>\n")
    return gallery


def main():
    parser = argparse.ArgumentParser(description="Retrieve directional panorama views with DINOv2 on CPU.")
    parser.add_argument("--manifest", type=Path, default=REPO.parent / "panorama_subset" / "manifest.csv")
    parser.add_argument("--output", type=Path, default=REPO / "retrieval_output")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--limit-panoramas", type=int, help="Use the first N manifest rows.")
    args = parser.parse_args()
    if args.batch_size < 1 or args.top_k < 1:
        parser.error("--batch-size and --top-k must be positive.")
    if args.limit_panoramas is not None and args.limit_panoramas < 2:
        parser.error("--limit-panoramas must be at least 2.")

    views = read_views(args.manifest.resolve(), args.limit_panoramas)
    args.output.mkdir(parents=True, exist_ok=True)
    embeddings = get_embeddings(views, args.output, args.batch_size)
    gallery = write_gallery(views, find_matches(views, embeddings, args.top_k), args.output)
    print(f"Gallery: {gallery.resolve()}")


if __name__ == "__main__":
    main()
