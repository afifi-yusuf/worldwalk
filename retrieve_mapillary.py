import argparse
import html
import json
import random
from dataclasses import dataclass
from pathlib import Path

import torch
from PIL import Image

from retrieve import REPO, get_embeddings, read_image


@dataclass(frozen=True)
class MapillaryView:
    panorama_id: str
    camera: str
    relative_path: str
    path: Path
    city: str
    view_id: str
    yaw: float
    pitch: float
    fov: float


def parse_args():
    parser = argparse.ArgumentParser(
        description="Retrieve cross-city Mapillary panorama views with DINOv2."
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=REPO.parent / "mapillary_data",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO / "mapillary_retrieval_output",
    )
    parser.add_argument(
        "--cities",
        nargs="+",
        help="Optional collection slugs. All discovered cities are used by default.",
    )
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument(
        "--query-count",
        type=int,
        help="Optional number of deterministic query views. All views are shown by default.",
    )
    parser.add_argument("--seed", type=int, default=280)
    args = parser.parse_args()
    if args.batch_size < 1 or args.top_k < 1:
        parser.error("--batch-size and --top-k must be positive")
    if args.query_count is not None and args.query_count < 1:
        parser.error("--query-count must be positive")
    return args


def city_label(city):
    return city.replace("_", " ").title()


def read_mapillary_views(data_root, selected_cities=None):
    if selected_cities:
        city_dirs = [data_root / city for city in selected_cities]
    else:
        city_dirs = sorted(
            path
            for path in data_root.iterdir()
            if path.is_dir()
            and (path / "metadata" / "views.jsonl").is_file()
        )

    views = []
    seen_view_ids = set()
    for city_dir in city_dirs:
        metadata_path = city_dir / "metadata" / "views.jsonl"
        if not metadata_path.is_file():
            raise FileNotFoundError(metadata_path)

        with metadata_path.open(encoding="utf-8") as file:
            for line_number, line in enumerate(file, start=1):
                if not line.strip():
                    continue
                record = json.loads(line)
                required = {
                    "view_id",
                    "panorama_id",
                    "path",
                    "yaw",
                    "pitch",
                    "fov",
                }
                missing = required.difference(record)
                if missing:
                    raise ValueError(
                        f"{metadata_path}:{line_number} is missing "
                        f"{', '.join(sorted(missing))}"
                    )

                view_id = str(record["view_id"])
                globally_unique_id = f"{city_dir.name}/{view_id}"
                if globally_unique_id in seen_view_ids:
                    raise ValueError(
                        f"Repeated view ID in {metadata_path}: {view_id}"
                    )
                seen_view_ids.add(globally_unique_id)

                path = city_dir / record["path"]
                if not path.is_file():
                    raise FileNotFoundError(path)
                yaw = float(record["yaw"])
                views.append(
                    MapillaryView(
                        panorama_id=str(record["panorama_id"]),
                        camera=f"YAW_{round(yaw):03d}",
                        relative_path=path.relative_to(data_root).as_posix(),
                        path=path,
                        city=city_dir.name,
                        view_id=view_id,
                        yaw=yaw,
                        pitch=float(record["pitch"]),
                        fov=float(record["fov"]),
                    )
                )

    city_count = len({view.city for view in views})
    if city_count < 2:
        raise ValueError("Cross-city retrieval requires at least two city collections.")
    return views


def choose_query_indices(view_count, query_count, seed):
    if query_count is None or query_count >= view_count:
        return list(range(view_count))
    return sorted(random.Random(seed).sample(range(view_count), query_count))


def find_cross_city_matches(views, embeddings, query_indices, top_k, seed):
    scores = embeddings @ embeddings.T
    rng = random.Random(seed)
    all_indices = list(range(len(views)))

    for query_index in query_indices:
        query = views[query_index]
        seen_panoramas = {query.panorama_id}
        matches = []
        ranked_indices = scores[query_index].argsort(
            descending=True, stable=True
        ).tolist()
        for neighbor_index in ranked_indices:
            neighbor = views[neighbor_index]
            if neighbor.city == query.city:
                continue
            if neighbor.panorama_id in seen_panoramas:
                continue
            seen_panoramas.add(neighbor.panorama_id)
            matches.append(
                (neighbor_index, scores[query_index, neighbor_index].item())
            )
            if len(matches) == top_k:
                break

        random_candidates = [
            index
            for index in all_indices
            if views[index].city != query.city
            and views[index].panorama_id not in seen_panoramas
        ]
        random_comparison = None
        if random_candidates:
            random_index = rng.choice(random_candidates)
            random_comparison = (
                random_index,
                scores[query_index, random_index].item(),
            )
        yield query_index, matches, random_comparison


def write_gallery(views, results, output):
    thumbnails = output / "thumbnails"
    thumbnails.mkdir(parents=True, exist_ok=True)
    for index, view in enumerate(views):
        thumbnail_path = thumbnails / f"{index}.jpg"
        image = read_image(view.path)
        image.thumbnail((360, 360), Image.Resampling.LANCZOS)
        image.save(thumbnail_path, quality=88, subsampling=0)

    def card(index, heading, score=None):
        view = views[index]
        score_text = f" / cosine {score:.3f}" if score is not None else ""
        details = (
            f"{city_label(view.city)} / panorama {view.panorama_id} / "
            f"yaw {view.yaw:.0f}° / pitch {view.pitch:.0f}° / FOV {view.fov:.0f}°"
            f"{score_text}"
        )
        heading = html.escape(heading)
        details = html.escape(details)
        return (
            '<figure class="card">'
            f'<a href="thumbnails/{index}.jpg">'
            f'<img src="thumbnails/{index}.jpg" loading="lazy" alt="{heading}"></a>'
            f"<figcaption><strong>{heading}</strong><span>{details}</span></figcaption>"
            "</figure>"
        )

    sections = []
    query_count = 0
    for query_index, matches, random_comparison in results:
        query_count += 1
        query = views[query_index]
        cards = [card(query_index, f"Query {query_count}")]
        cards.extend(
            card(neighbor_index, f"Neighbor {rank}", score)
            for rank, (neighbor_index, score) in enumerate(matches, start=1)
        )
        if random_comparison is not None:
            random_index, random_score = random_comparison
            cards.append(card(random_index, "Random comparison", random_score))
        sections.append(
            '<section class="query">'
            f"<h2>Query {query_count} <span>{html.escape(city_label(query.city))}"
            f" / yaw {query.yaw:.0f}°</span></h2>"
            f'<div class="views">{"".join(cards)}</div></section>'
        )

    gallery = output / "gallery.html"
    gallery.write_text(
        f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Cross-city Mapillary retrieval</title>
<style>
:root {{ color-scheme: light dark; font-family: system-ui, sans-serif; }}
body {{ margin: 0 auto; max-width: 1800px; padding: 24px; }}
h1 {{ margin-bottom: 6px; }}
h2 {{ border-top: 2px solid #888; padding-top: 24px; }}
h2 span {{ color: #777; font-size: 0.8em; font-weight: normal; }}
.views {{
  display: grid;
  gap: 12px;
  grid-template-columns: repeat(auto-fit, minmax(190px, 1fr));
}}
.card {{ margin: 0; min-width: 0; }}
.card img {{
  aspect-ratio: 1;
  background: #8882;
  display: block;
  object-fit: contain;
  width: 100%;
}}
.card figcaption {{ overflow-wrap: anywhere; padding: 7px 2px; }}
.card figcaption span {{ display: block; font-size: 0.84rem; margin-top: 3px; }}
</style>
</head>
<body>
<h1>Cross-city Mapillary retrieval</h1>
<p>{query_count} query views. Every nearest neighbor and random comparison is
from a different city than its query. Neighbors are ranked by cosine similarity,
with at most one view from each destination panorama.</p>
{"".join(sections)}
</body>
</html>
""",
        encoding="utf-8",
    )
    return gallery


def main():
    args = parse_args()
    data_root = args.data.resolve()
    views = read_mapillary_views(data_root, args.cities)
    cities = sorted({view.city for view in views})
    panoramas = {view.panorama_id for view in views}
    print(
        f"Loaded {len(views)} views from {len(panoramas)} panoramas "
        f"across {len(cities)} cities."
    )

    args.output.mkdir(parents=True, exist_ok=True)
    embeddings = get_embeddings(views, args.output.resolve(), args.batch_size)
    query_indices = choose_query_indices(
        len(views), args.query_count, args.seed
    )
    results = find_cross_city_matches(
        views,
        embeddings,
        query_indices,
        args.top_k,
        args.seed,
    )
    gallery = write_gallery(views, results, args.output.resolve())
    print(f"Gallery: {gallery}")


if __name__ == "__main__":
    main()
