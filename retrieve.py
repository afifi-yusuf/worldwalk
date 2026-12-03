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
EMBEDDING_DIM = 384
STORE_FORMAT_VERSION = 1
STORE_FILENAME = "embedding_store.pt"
CHECKPOINT_VIEWS = 100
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


def embedding_configuration():
    return {
        "model": MODEL,
        "model_repo": MODEL_REPO,
        "input_size": INPUT_SIZE,
        "preprocessing": "exif-rgb-bicubic-mean-pad-imagenet-v1",
        "embedding_dim": EMBEDDING_DIM,
    }


def view_cache_record(view):
    info = view.path.stat()
    metadata = {
        "panorama_id": view.panorama_id,
        "camera": view.camera,
        "path": view.relative_path,
        "size": info.st_size,
        "modified_ns": info.st_mtime_ns,
    }
    fingerprint = hashlib.sha256(
        json.dumps(metadata, sort_keys=True).encode()
    ).hexdigest()
    return {**metadata, "fingerprint": fingerprint}


def empty_embedding_store():
    return [], torch.empty((0, EMBEDDING_DIM), dtype=torch.float32)


def load_embedding_store(path):
    if not path.is_file():
        return empty_embedding_store()

    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
        records = payload["records"]
        embeddings = payload["embeddings"]
        if payload.get("format_version") != STORE_FORMAT_VERSION:
            raise ValueError("unsupported store format")
        if payload.get("configuration") != embedding_configuration():
            raise ValueError("model or preprocessing configuration changed")
        if not isinstance(records, list) or not isinstance(embeddings, torch.Tensor):
            raise ValueError("invalid records or embedding tensor")
        if embeddings.ndim != 2 or embeddings.shape != (
            len(records),
            EMBEDDING_DIM,
        ):
            raise ValueError("record and embedding dimensions do not agree")
        fingerprints = [record.get("fingerprint") for record in records]
        if None in fingerprints or len(set(fingerprints)) != len(fingerprints):
            raise ValueError("missing or repeated view fingerprints")
    except (KeyError, OSError, RuntimeError, TypeError, ValueError) as error:
        print(
            f"Ignoring incompatible embedding store {path}: {error}",
            flush=True,
        )
        return empty_embedding_store()

    return records, embeddings.to(dtype=torch.float32)


def save_embedding_store(path, records, embeddings):
    with NamedTemporaryFile(dir=path.parent, suffix=".pt", delete=False) as file:
        temporary = Path(file.name)
    try:
        torch.save(
            {
                "format_version": STORE_FORMAT_VERSION,
                "configuration": embedding_configuration(),
                "records": records,
                "embeddings": embeddings.contiguous(),
            },
            temporary,
        )
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def get_embeddings(views, output, batch_size):
    if not views:
        raise ValueError("Cannot embed an empty view collection")

    output.mkdir(parents=True, exist_ok=True)
    store_path = output / STORE_FILENAME
    store_records, store_embeddings = load_embedding_store(store_path)
    store_index = {
        record["fingerprint"]: index
        for index, record in enumerate(store_records)
    }

    current_records = [view_cache_record(view) for view in views]
    ordered_embeddings = [None] * len(views)
    missing = []
    for index, (view, record) in enumerate(zip(views, current_records)):
        stored_index = store_index.get(record["fingerprint"])
        if stored_index is None:
            missing.append((index, view, record))
        else:
            ordered_embeddings[index] = store_embeddings[stored_index]

    reused = len(views) - len(missing)
    print(
        f"Embedding store: reused {reused}/{len(views)} views; "
        f"{len(missing)} need inference.",
        flush=True,
    )
    if not missing:
        return torch.stack(ordered_embeddings)

    model = torch.hub.load(MODEL_REPO, MODEL, trust_repo=True, skip_validation=True)
    model = model.to(device="cpu", dtype=torch.float32).eval()
    pending_records = []
    pending_embeddings = []
    pending_count = 0
    start = perf_counter()

    def checkpoint():
        nonlocal store_embeddings, pending_records, pending_embeddings, pending_count
        if not pending_records:
            return
        new_embeddings = torch.cat(pending_embeddings)
        store_records.extend(pending_records)
        store_embeddings = torch.cat((store_embeddings, new_embeddings), dim=0)
        save_embedding_store(store_path, store_records, store_embeddings)
        print(
            f"Checkpointed {len(store_records)} embeddings to {store_path}",
            flush=True,
        )
        pending_records = []
        pending_embeddings = []
        pending_count = 0

    with torch.inference_mode():
        for offset in range(0, len(missing), batch_size):
            batch_items = missing[offset:offset + batch_size]
            inputs = torch.stack(
                [image_tensor(view.path) for _, view, _ in batch_items]
            )
            batch_embeddings = torch.nn.functional.normalize(
                model(inputs),
                dim=1,
            ).cpu()
            for row, (view_index, _, _) in enumerate(batch_items):
                ordered_embeddings[view_index] = batch_embeddings[row]
            pending_records.extend(record for _, _, record in batch_items)
            pending_embeddings.append(batch_embeddings)
            pending_count += len(batch_items)

            done = offset + len(batch_items)
            print(
                f"Embedded {done}/{len(missing)} missing views "
                f"({reused + done}/{len(views)} available) in "
                f"{perf_counter() - start:.1f}s",
                flush=True,
            )
            if pending_count >= CHECKPOINT_VIEWS:
                checkpoint()

    checkpoint()
    return torch.stack(ordered_embeddings)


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
