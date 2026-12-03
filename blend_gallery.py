import argparse
import html
import random
from pathlib import Path

from PIL import Image

from blend_views import horizontal_mask, prepare_images
from retrieve import REPO, find_matches, get_embeddings, read_views


DEFAULT_BLEND_WIDTHS = (0.15, 0.35, 0.60)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Build an HTML panel of automatic KNN spatial blends."
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=REPO.parent / "panorama_subset" / "manifest.csv",
    )
    parser.add_argument(
        "--embedding-output",
        type=Path,
        default=REPO / "retrieval_output",
        help="Directory containing or receiving the DINOv2 embedding cache",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO / "blend_gallery_output",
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
        parser.error("Every --blend-widths value must be greater than 0.0 and at most 1.0")
    return args


def select_query_indices(views, count, seed):
    indices_by_panorama = {}
    for index, view in enumerate(views):
        indices_by_panorama.setdefault(view.panorama_id, []).append(index)

    if count > len(indices_by_panorama):
        raise ValueError(
            f"Requested {count} queries, but only {len(indices_by_panorama)} panoramas exist."
        )

    rng = random.Random(seed)
    panorama_ids = sorted(indices_by_panorama)
    rng.shuffle(panorama_ids)
    return [
        rng.choice(indices_by_panorama[panorama_id])
        for panorama_id in panorama_ids[:count]
    ]


def camera_name(view):
    return view.camera.removeprefix("CAM_").title()


def save_view_preview(view, index, directory, width):
    output = directory / f"view-{index}.jpg"
    if output.is_file():
        return output

    image, _ = prepare_images(view.path, view.path, width)
    image.save(output, quality=90, subsampling=0)
    return output


def relative_url(path, output):
    return path.relative_to(output).as_posix()


def image_card(path, output, heading, details):
    url = html.escape(relative_url(path, output), quote=True)
    return (
        '<figure class="card">'
        f'<a href="{url}"><img src="{url}" loading="lazy" alt="{html.escape(heading, quote=True)}"></a>'
        f"<figcaption><strong>{html.escape(heading)}</strong>"
        f"<span>{html.escape(details)}</span></figcaption></figure>"
    )


def build_gallery(views, embeddings, args):
    output = args.output.resolve()
    assets = output / "assets"
    view_assets = assets / "views"
    blend_assets = assets / "blends"
    view_assets.mkdir(parents=True, exist_ok=True)
    blend_assets.mkdir(parents=True, exist_ok=True)

    panorama_count = len({view.panorama_id for view in views})
    if args.top_k >= panorama_count:
        raise ValueError(
            f"--top-k must be smaller than the {panorama_count} available panoramas."
        )

    query_indices = select_query_indices(views, args.query_count, args.seed)
    all_matches = list(find_matches(views, embeddings, args.top_k))

    sections = []
    blend_count = 0
    for query_number, query_index in enumerate(query_indices, start=1):
        query = views[query_index]
        query_preview = save_view_preview(
            query, query_index, view_assets, args.preview_width
        )
        neighbor_rows = []

        for rank, (neighbor_index, score) in enumerate(
            all_matches[query_index][0], start=1
        ):
            neighbor = views[neighbor_index]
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
                    f"{camera_name(query)} / {query.panorama_id}",
                ),
                image_card(
                    neighbor_preview,
                    output,
                    f"Neighbor {rank}",
                    f"cosine {score:.3f} / {camera_name(neighbor)} / {neighbor.panorama_id}",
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
                            f"{args.direction}"
                        ),
                    )
                )

            neighbor_rows.append(
                '<article class="neighbor">'
                f"<h3>Neighbor {rank} <span>cosine {score:.3f}</span></h3>"
                f'<div class="images">{"".join(cards)}</div></article>'
            )

        sections.append(
            '<section class="query">'
            f"<h2>Query {query_number} <span>{html.escape(camera_name(query))} / "
            f"{html.escape(query.panorama_id)}</span></h2>"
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
<title>Automatic KNN blend gallery</title>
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
<h1>Automatic KNN blend gallery</h1>
<p>{args.query_count} deterministic query views, {args.top_k} distinct-panorama
neighbors per query, cosine similarity ranking, and blend widths {html.escape(widths)}.
Direction is {html.escape(args.direction)} and center is {args.center:.2f}.</p>
{"".join(sections)}
</body>
</html>
""",
        encoding="utf-8",
    )
    return gallery, blend_count


def main():
    args = parse_args()
    views = read_views(args.manifest.resolve(), limit=None)
    args.embedding_output.mkdir(parents=True, exist_ok=True)
    embeddings = get_embeddings(views, args.embedding_output.resolve(), args.batch_size)
    gallery, blend_count = build_gallery(views, embeddings, args)
    print(f"Generated {blend_count} blend previews.")
    print(f"Gallery: {gallery}")


if __name__ == "__main__":
    main()
