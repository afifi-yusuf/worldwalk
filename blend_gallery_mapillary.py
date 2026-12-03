import argparse
import html
from pathlib import Path

from PIL import Image

from blend_gallery import DEFAULT_BLEND_WIDTHS, image_card
from blend_views import horizontal_mask, prepare_images
from retrieve import REPO, get_embeddings
from retrieve_mapillary import (
    city_label,
    find_cross_city_matches,
    read_mapillary_views,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Build an HTML panel of cross-city Mapillary KNN blends."
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=REPO.parent / "mapillary_data",
    )
    parser.add_argument(
        "--embedding-output",
        type=Path,
        default=REPO / "mapillary_retrieval_output",
        help="Directory containing the Mapillary DINOv2 embedding cache",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO / "mapillary_blend_gallery_output",
    )
    parser.add_argument(
        "--cities",
        nargs="+",
        help="Optional collection slugs. All discovered cities are used by default.",
    )
    parser.add_argument("--query-count", type=int, default=10)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument(
        "--blend-widths",
        type=float,
        nargs="+",
        default=DEFAULT_BLEND_WIDTHS,
        metavar="FRACTION",
    )
    parser.add_argument(
        "--direction",
        choices=("left-to-right", "right-to-left"),
        default="left-to-right",
    )
    parser.add_argument("--center", type=float, default=0.5)
    parser.add_argument("--preview-width", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seed", type=int, default=280)
    args = parser.parse_args()

    if args.query_count < 1 or args.top_k < 1:
        parser.error("--query-count and --top-k must be positive")
    if args.preview_width < 1 or args.batch_size < 1:
        parser.error("--preview-width and --batch-size must be positive")
    if not 0.0 <= args.center <= 1.0:
        parser.error("--center must be between 0.0 and 1.0")
    if any(width <= 0.0 or width > 1.0 for width in args.blend_widths):
        parser.error(
            "Every --blend-widths value must be greater than 0.0 and at most 1.0"
        )
    return args


def select_high_score_queries(views, embeddings, count):
    if count > len(views):
        raise ValueError(
            f"Requested {count} queries, but only {len(views)} views exist."
        )

    indices_by_city = {}
    for index, view in enumerate(views):
        indices_by_city.setdefault(view.city, []).append(index)

    scores = embeddings @ embeddings.T
    best_cross_city_score = {}
    for city, query_indices in indices_by_city.items():
        other_indices = [
            index for index, view in enumerate(views) if view.city != city
        ]
        for query_index in query_indices:
            best_cross_city_score[query_index] = float(
                scores[query_index, other_indices].max()
            )
        query_indices.sort(
            key=lambda index: best_cross_city_score[index],
            reverse=True,
        )

    selected = []
    cities = sorted(indices_by_city)
    while len(selected) < count:
        added = False
        for city in cities:
            if indices_by_city[city] and len(selected) < count:
                selected.append(indices_by_city[city].pop(0))
                added = True
        if not added:
            break
    return selected


def save_view_preview(view, index, directory, width):
    output = directory / f"view-{index}.jpg"
    image, _ = prepare_images(view.path, view.path, width)
    image.save(output, quality=90, subsampling=0)
    return output


def view_details(view):
    return (
        f"{city_label(view.city)} / panorama {view.panorama_id} / "
        f"yaw {view.yaw:.0f}° / pitch {view.pitch:.0f}° / FOV {view.fov:.0f}°"
    )


def build_gallery(views, embeddings, args):
    output = args.output.resolve()
    view_assets = output / "assets" / "views"
    blend_assets = output / "assets" / "blends"
    view_assets.mkdir(parents=True, exist_ok=True)
    blend_assets.mkdir(parents=True, exist_ok=True)

    query_indices = select_high_score_queries(
        views, embeddings, args.query_count
    )
    results = find_cross_city_matches(
        views,
        embeddings,
        query_indices,
        args.top_k,
        args.seed,
    )

    sections = []
    blend_count = 0
    for query_number, (query_index, matches, _) in enumerate(results, start=1):
        query = views[query_index]
        query_preview = save_view_preview(
            query, query_index, view_assets, args.preview_width
        )
        neighbor_rows = []

        for rank, (neighbor_index, score) in enumerate(matches, start=1):
            neighbor = views[neighbor_index]
            if neighbor.city == query.city:
                raise AssertionError("Cross-city filter returned a same-city neighbor")
            neighbor_preview = save_view_preview(
                neighbor, neighbor_index, view_assets, args.preview_width
            )
            first, second = prepare_images(
                query.path, neighbor.path, args.preview_width
            )

            cards = [
                image_card(
                    query_preview,
                    output,
                    f"Query {query_number}",
                    view_details(query),
                ),
                image_card(
                    neighbor_preview,
                    output,
                    f"Neighbor {rank}",
                    f"cosine {score:.3f} / {view_details(neighbor)}",
                ),
            ]

            for blend_width in args.blend_widths:
                width_label = round(blend_width * 100)
                blend_path = blend_assets / (
                    f"query-{query_index}__neighbor-{rank}-{neighbor_index}"
                    f"__width-{width_label:03d}__{args.direction}.jpg"
                )
                mask = horizontal_mask(
                    first.size, args.direction, blend_width, args.center
                )
                Image.composite(second, first, mask).save(
                    blend_path, quality=90, subsampling=0
                )
                blend_count += 1
                cards.append(
                    image_card(
                        blend_path,
                        output,
                        f"Neighbor {rank} blend",
                        (
                            f"cosine {score:.3f} / width {blend_width:.2f} / "
                            f"{args.direction} / {city_label(query.city)} to "
                            f"{city_label(neighbor.city)}"
                        ),
                    )
                )

            neighbor_rows.append(
                '<article class="neighbor">'
                f"<h3>Neighbor {rank} <span>{html.escape(city_label(query.city))} "
                f"to {html.escape(city_label(neighbor.city))} / cosine {score:.3f}</span></h3>"
                f'<div class="images">{"".join(cards)}</div></article>'
            )

        sections.append(
            '<section class="query">'
            f"<h2>Query {query_number} <span>{html.escape(view_details(query))}</span></h2>"
            f'{"".join(neighbor_rows)}</section>'
        )

    widths = ", ".join(f"{width:.2f}" for width in args.blend_widths)
    gallery = output / "index.html"
    gallery.write_text(
        f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Cross-city Mapillary blend gallery</title>
<style>
:root {{ color-scheme: light dark; font-family: system-ui, sans-serif; }}
body {{ margin: 0 auto; max-width: 1800px; padding: 24px; }}
h1 {{ margin-bottom: 6px; }}
h2 {{ border-top: 2px solid #888; padding-top: 24px; }}
h2 span, h3 span {{ color: #777; font-size: 0.8em; font-weight: normal; }}
.neighbor {{ border-top: 1px solid #aaa8; padding: 8px 0 22px; }}
.images {{
  display: grid;
  gap: 12px;
  grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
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
.card figcaption span {{ display: block; font-size: 0.86rem; margin-top: 3px; }}
</style>
</head>
<body>
<h1>Cross-city Mapillary blend gallery</h1>
<p>{args.query_count} high-confidence, city-balanced query views,
{args.top_k} cross-city neighbors per query, and spatial blend widths
{html.escape(widths)}. Queries are ranked within each city by the cosine score
of their strongest cross-city match. Direction is
{html.escape(args.direction)} and center is {args.center:.2f}.</p>
{"".join(sections)}
</body>
</html>
""",
        encoding="utf-8",
    )
    return gallery, blend_count


def main():
    args = parse_args()
    views = read_mapillary_views(args.data.resolve(), args.cities)
    args.embedding_output.mkdir(parents=True, exist_ok=True)
    embeddings = get_embeddings(
        views, args.embedding_output.resolve(), args.batch_size
    )
    gallery, blend_count = build_gallery(views, embeddings, args)
    print(f"Generated {blend_count} cross-city blend previews.")
    print(f"Gallery: {gallery}")


if __name__ == "__main__":
    main()
