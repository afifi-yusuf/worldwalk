import argparse
import html
from dataclasses import dataclass
from pathlib import Path

import torch
from PIL import Image, ImageDraw

from local_embeddings import get_spatial_embeddings
from retrieve import REPO, read_image
from retrieve_mapillary import (
    city_label,
    choose_query_indices,
    read_mapillary_views,
)


@dataclass(frozen=True)
class LocalMatch:
    neighbor_index: int
    global_score: float
    local_score: float
    combined_score: float
    query_band: int
    neighbor_band: int


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Retrieve cross-city views with global DINOv2 CLS embeddings and "
            "rerank them using full-height vertical patch-token bands."
        )
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=REPO.parent / "mapillary_data",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO / "mapillary_local_retrieval_output",
    )
    parser.add_argument(
        "--cities",
        nargs="+",
        help="Optional collection slugs. All discovered cities are used by default.",
    )
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--query-count", type=int, default=100)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument(
        "--global-candidates",
        type=int,
        default=100,
        help="Cross-city panoramas retained by global retrieval before local reranking",
    )
    parser.add_argument("--global-weight", type=float, default=0.4)
    parser.add_argument("--local-weight", type=float, default=0.6)
    parser.add_argument("--band-width-tokens", type=int, default=3)
    parser.add_argument("--band-stride-tokens", type=int, default=1)
    parser.add_argument("--seed", type=int, default=280)
    args = parser.parse_args()

    if args.batch_size < 1 or args.query_count < 1 or args.top_k < 1:
        parser.error("--batch-size, --query-count, and --top-k must be positive")
    if args.global_candidates < args.top_k:
        parser.error("--global-candidates must be at least --top-k")
    if args.global_weight < 0.0 or args.local_weight < 0.0:
        parser.error("Similarity weights cannot be negative")
    if args.global_weight + args.local_weight == 0.0:
        parser.error("At least one similarity weight must be positive")
    if args.band_width_tokens < 1 or args.band_stride_tokens < 1:
        parser.error("Band width and stride must be positive")
    return args


def normalize_weights(global_weight, local_weight):
    total = global_weight + local_weight
    return global_weight / total, local_weight / total


def global_candidate_indices(
    views,
    global_embeddings,
    query_index,
    candidate_count,
):
    query = views[query_index]
    scores = global_embeddings @ global_embeddings[query_index]
    ranked = scores.argsort(descending=True, stable=True).tolist()
    candidates = []
    seen_panoramas = {query.panorama_id}
    for index in ranked:
        view = views[index]
        if view.city == query.city or view.panorama_id in seen_panoramas:
            continue
        seen_panoramas.add(view.panorama_id)
        candidates.append((index, float(scores[index])))
        if len(candidates) == candidate_count:
            break
    return candidates


def best_band_match(query_bands, neighbor_bands):
    similarities = query_bands.float() @ neighbor_bands.float().T
    flat_index = int(similarities.argmax())
    neighbor_band_count = similarities.shape[1]
    query_band, neighbor_band = divmod(flat_index, neighbor_band_count)
    return query_band, neighbor_band, float(
        similarities[query_band, neighbor_band]
    )


def find_local_matches(
    views,
    global_embeddings,
    band_embeddings,
    query_indices,
    global_candidates,
    top_k,
    global_weight,
    local_weight,
):
    global_weight, local_weight = normalize_weights(
        global_weight,
        local_weight,
    )
    for query_index in query_indices:
        matches = []
        candidates = global_candidate_indices(
            views,
            global_embeddings,
            query_index,
            global_candidates,
        )
        for neighbor_index, global_score in candidates:
            query_band, neighbor_band, local_score = best_band_match(
                band_embeddings[query_index],
                band_embeddings[neighbor_index],
            )
            combined_score = (
                global_weight * global_score + local_weight * local_score
            )
            matches.append(
                LocalMatch(
                    neighbor_index=neighbor_index,
                    global_score=global_score,
                    local_score=local_score,
                    combined_score=combined_score,
                    query_band=query_band,
                    neighbor_band=neighbor_band,
                )
            )
        matches.sort(key=lambda match: match.combined_score, reverse=True)
        yield query_index, matches[:top_k]


def band_bounds(band_index, configuration):
    start = configuration["band_starts"][band_index]
    width = configuration["band_width_tokens"]
    grid_size = configuration["patch_grid_size"]
    return start / grid_size, (start + width) / grid_size


def save_band_preview(
    view,
    view_index,
    band_index,
    configuration,
    directory,
):
    path = directory / f"view-{view_index}__band-{band_index:02d}.jpg"
    if path.is_file():
        return path

    image = read_image(view.path)
    image.thumbnail((480, 480), Image.Resampling.LANCZOS)
    left_fraction, right_fraction = band_bounds(band_index, configuration)
    left = round(left_fraction * image.width)
    right = round(right_fraction * image.width)
    overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    line_width = max(2, round(image.width / 140))
    draw.rectangle(
        (left, 0, max(left, right - 1), image.height - 1),
        fill=(255, 85, 0, 48),
        outline=(255, 85, 0, 255),
        width=line_width,
    )
    highlighted = Image.alpha_composite(image.convert("RGBA"), overlay).convert("RGB")
    highlighted.save(path, quality=90, subsampling=0)
    return path


def view_details(view, band_index, configuration):
    left, right = band_bounds(band_index, configuration)
    center = (left + right) / 2
    return (
        f"{city_label(view.city)} / panorama {view.panorama_id} / "
        f"yaw {view.yaw:.0f}° / band {band_index + 1} / "
        f"horizontal center {center:.3f}"
    )


def image_card(path, output, heading, details):
    relative = path.relative_to(output).as_posix()
    return (
        '<figure class="card">'
        f'<a href="{html.escape(relative)}">'
        f'<img src="{html.escape(relative)}" loading="lazy" '
        f'alt="{html.escape(heading)}"></a>'
        f'<figcaption><strong>{html.escape(heading)}</strong>'
        f'<span>{html.escape(details)}</span></figcaption></figure>'
    )


def write_gallery(views, results, configuration, args):
    output = args.output.resolve()
    previews = output / "band_previews"
    previews.mkdir(parents=True, exist_ok=True)
    sections = []

    for query_number, (query_index, matches) in enumerate(results, start=1):
        query = views[query_index]
        rows = []
        for rank, match in enumerate(matches, start=1):
            neighbor = views[match.neighbor_index]
            query_path = save_band_preview(
                query,
                query_index,
                match.query_band,
                configuration,
                previews,
            )
            neighbor_path = save_band_preview(
                neighbor,
                match.neighbor_index,
                match.neighbor_band,
                configuration,
                previews,
            )
            score_details = (
                f"combined {match.combined_score:.3f} / "
                f"global {match.global_score:.3f} / local {match.local_score:.3f}"
            )
            cards = [
                image_card(
                    query_path,
                    output,
                    f"Query {query_number} band",
                    view_details(query, match.query_band, configuration),
                ),
                image_card(
                    neighbor_path,
                    output,
                    f"Neighbor {rank} band",
                    f"{score_details} / "
                    f"{view_details(neighbor, match.neighbor_band, configuration)}",
                ),
            ]
            rows.append(
                '<article class="match">'
                f"<h3>Neighbor {rank} <span>{html.escape(score_details)}</span></h3>"
                f'<div class="images">{"".join(cards)}</div></article>'
            )

        sections.append(
            '<section class="query">'
            f"<h2>Query {query_number} <span>{html.escape(city_label(query.city))} "
            f"/ panorama {html.escape(query.panorama_id)}</span></h2>"
            f'{"".join(rows)}</section>'
        )

    gallery = output / "gallery.html"
    gallery.write_text(
        f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Local vertical-band Mapillary retrieval</title>
<style>
:root {{ color-scheme: light dark; font-family: system-ui, sans-serif; }}
body {{ margin: 0 auto; max-width: 1500px; padding: 24px; }}
h2 {{ border-top: 2px solid #888; padding-top: 24px; }}
h2 span, h3 span {{ color: #777; font-size: 0.82em; font-weight: normal; }}
.match {{ border-top: 1px solid #8886; margin-top: 18px; }}
.images {{ display: grid; gap: 16px; grid-template-columns: repeat(2, minmax(0, 1fr)); }}
.card {{ margin: 0; min-width: 0; }}
.card img {{ background: #8882; display: block; width: 100%; }}
.card figcaption {{ overflow-wrap: anywhere; padding: 7px 2px; }}
.card figcaption span {{ display: block; font-size: 0.84rem; margin-top: 3px; }}
</style>
</head>
<body>
<h1>Local vertical-band Mapillary retrieval</h1>
<p>{args.query_count} deterministic query views. Global CLS similarity selects
{args.global_candidates} cross-city panorama candidates, then the strongest
full-height vertical-band match reranks them. Orange overlays show the matched
regions. Scores use normalized weights {args.global_weight:g} global and
{args.local_weight:g} local.</p>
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
        f"across {len(cities)} cities.",
        flush=True,
    )

    args.output.mkdir(parents=True, exist_ok=True)
    global_embeddings, band_embeddings, configuration = get_spatial_embeddings(
        views,
        args.output.resolve(),
        args.batch_size,
        args.band_width_tokens,
        args.band_stride_tokens,
    )
    query_indices = choose_query_indices(
        len(views),
        args.query_count,
        args.seed,
    )
    results = find_local_matches(
        views,
        global_embeddings,
        band_embeddings,
        query_indices,
        args.global_candidates,
        args.top_k,
        args.global_weight,
        args.local_weight,
    )
    gallery = write_gallery(views, results, configuration, args)
    print(f"Gallery: {gallery}", flush=True)


if __name__ == "__main__":
    main()
