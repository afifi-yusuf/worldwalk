"""Command line interface: ``worldwalk <command> --help``.

Typical pipeline::

    worldwalk fetch panoramax --place Paris --max 60
    worldwalk fetch mapillary --place Tokyo --max 200        # needs MAPILLARY_ACCESS_TOKEN
    worldwalk embed --models dinov2,embeddinggemma2,siglip2
    worldwalk graph --model dinov2
    worldwalk serve                                          # http://localhost:8000
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from . import config


def _store():
    from .store import Store

    config.ensure_dirs()
    return Store()


# ---------------------------------------------------------------------------
# fetch
# ---------------------------------------------------------------------------


def cmd_fetch(args):
    from . import cities
    from .sources.common import ingest, select_diverse

    st = _store()
    if args.source == "synthetic":
        return _fetch_synthetic(st, args)
    if args.source == "streetview":
        return _fetch_streetview(st, args)

    if args.bbox:
        name, bbox = args.place or "custom", cities.parse_bbox(args.bbox)
    elif args.place:
        name, bbox = cities.lookup(args.place)
    else:
        sys.exit("give --place NAME or --bbox min_lon,min_lat,max_lon,max_lat (see `worldwalk places`)")
    country = args.country or cities.country_of(name)
    t0 = time.time()
    if args.source == "panoramax":
        from .sources import panoramax

        cands = panoramax.search(bbox)
    elif args.source == "mapillary":
        from .sources import mapillary

        cands = mapillary.search(bbox)
    else:
        sys.exit(f"unknown source {args.source}")
    print(f"found {len(cands)} panoramas around {name} in {time.time() - t0:.0f}s")
    chosen = select_diverse(cands, args.max, args.min_spacing, args.per_sequence, seed=args.seed)
    print(f"selected {len(chosen)} spread-out panoramas (min spacing {args.min_spacing} m)")
    added = ingest(st, chosen, name, country, workers=args.workers)
    print(f"added {len(added)} → {len(st)} panoramas in {config.DATA_DIR}")


def _fetch_synthetic(st, args):
    from .sources.synthetic import BIOMES, generate
    from .store import Pano, write_pano_images

    import numpy as np

    rng = np.random.default_rng(args.seed)
    # Fake geography so maps and distance filters behave.
    anchors = {"city": (37.78, -122.42), "desert": (36.46, -116.87), "forest": (47.6, -121.7),
               "snow": (45.92, 6.87), "coast": (43.3, 5.37)}
    n_added = 0
    for i in range(args.max):
        biome = BIOMES[i % len(BIOMES)]
        seed = args.seed * 1000 + i
        pid = f"syn_{biome}_{seed}"
        if pid in st:
            continue
        lat0, lon0 = anchors[biome]
        write_pano_images(pid, generate(biome, seed))
        st.add(Pano(id=pid, source="synthetic", source_id=str(seed), lat=lat0 + rng.normal(0, 0.05),
                    lon=lon0 + rng.normal(0, 0.05), city=f"Synthetic {biome}", country="XX",
                    extra={"biome": biome}))
        n_added += 1
    print(f"generated {n_added} synthetic panoramas → {len(st)} total")


def _fetch_streetview(st, args):
    from .sources import streetview
    from .sources.common import ingest

    if args.lat is None or args.lon is None:
        sys.exit("streetview needs --lat and --lon (one panorama per location)")
    budget = streetview.Budget(args.budget)
    cand = streetview.lookup(args.lat, args.lon)
    if cand is None:
        sys.exit("no Street View panorama near that point")
    print(f"found {cand.source_id} ({cand.captured_at}); this costs {len(streetview.FACES)} billed requests "
          f"(~${len(streetview.FACES) * streetview.COST_PER_REQUEST:.3f})")
    ingest(st, [cand], args.place, args.country, workers=1, fetch_bytes=streetview.make_fetcher(budget))
    print(f"lifetime Street View usage: {budget.usage['requests']} requests (~${budget.spent_usd:.2f})")


def cmd_import(args):
    from .sources.local import import_folder

    st = _store()
    added = import_folder(st, Path(args.folder).expanduser(), args.place, args.country, args.limit)
    print(f"imported {len(added)} panoramas → {len(st)} total")


def cmd_places(args):
    from .cities import PLACES

    for name, (country, lat, lon, r, tags) in sorted(PLACES.items()):
        print(f"{name:18s} {country}  ({lat:8.4f}, {lon:9.4f})  r={r:>3} km  {', '.join(tags)}")


def cmd_status(args):
    from .embed.pipeline import available_models
    from .graph import load_graph, summarize

    st = _store()
    print(f"data dir: {config.DATA_DIR}")
    print(f"panoramas: {len(st)}")
    for c, n in st.cities().items():
        print(f"  {n:5d}  {c}")
    print(f"embeddings: {', '.join(available_models()) or '-'}")
    for p in sorted(config.GRAPH_DIR.glob("*.npz")) if config.GRAPH_DIR.exists() else []:
        print("graph:", json.dumps(summarize(load_graph(p.stem))))


# ---------------------------------------------------------------------------
# processing
# ---------------------------------------------------------------------------


def cmd_level(args):
    from .level import level_dataset

    level_dataset(_store(), force=args.force, max_angle=args.max_angle)


def cmd_embed(args):
    from .descriptors import compute_descriptors
    from .embed.pipeline import embed_dataset

    st = _store()
    compute_descriptors(st, force=args.force)
    for m in [x.strip() for x in args.models.split(",") if x.strip()]:
        embed_dataset(m, st, n_views=args.views, fov=args.fov, force=args.force)


def cmd_graph(args):
    from .graph import build_graph, summarize

    st = _store()
    weights = json.loads(args.weights) if args.weights else None
    for m in [x.strip() for x in args.model.split(",") if x.strip()]:
        t0 = time.time()
        g = build_graph(m, st, k=args.k, candidates=args.candidates, min_dist_m=args.min_dist, weights=weights)
        print(f"[{m}] built in {time.time() - t0:.1f}s:", json.dumps(summarize(g)))


def cmd_journey(args):
    from .graph import PlanRequest, load_graph, plan_with_unique_panos
    from .journey import build_journey

    st = _store()
    g = load_graph(args.model)
    if g is None:
        sys.exit(f"no graph for {args.model}")
    import random

    start = args.start or random.choice(g.pano_ids)
    end = args.end or random.choice([p for p in g.pano_ids if st[p].city != st[start].city] or g.pano_ids)
    pl = plan_with_unique_panos(g, PlanRequest(start=start, end=end, degrees=args.degrees))
    j = build_journey(st, g, pl, width=args.width)
    for i, seg in enumerate(j["segments"]):
        t = j["transitions"][i] if i < len(j["transitions"]) else None
        q = f"  → q={t['scores']['quality']:.2f} at {t['center']:.0f}°" if t else ""
        print(f"{i:2d}. {seg['pano']:28s} {seg['city'] or '':18s}{q}")
    print(f"total {j['total_degrees']:.0f}°, {j['stats']['km_travelled']} km")
    out = Path(args.out or (config.DATA_DIR / "journeys" / f"{j['id']}.json"))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(j))
    print(f"saved {out}")
    if args.bake:
        _bake(j, args.bake, args.method, args.align, args.ppd)


def _bake(j, out, method, align, ppd):
    from PIL import Image

    from .render import JourneyRenderer, Options

    r = JourneyRenderer(j)
    img = r.render_strip(0, j["total_degrees"], ppd=ppd, pitch_lo=-50, pitch_hi=50,
                         opt=Options(method=method, align=align))
    Image.fromarray(img).save(out, quality=92)
    print(f"baked {img.shape[1]}x{img.shape[0]} long panorama → {out}")


def cmd_bake(args):
    j = json.loads(Path(args.journey).read_text())
    _bake(j, args.out, args.method, args.align, args.ppd)


def cmd_eval(args):
    from . import evaluate

    if args.what == "retrieval":
        evaluate.eval_retrieval(_store(), args.models.split(","), n_queries=args.n, k=args.k, out=args.out)
    elif args.what == "blending":
        evaluate.eval_blending(_store(), args.model, n=args.n, out=args.out)
    elif args.what == "study":
        print(json.dumps(evaluate.study_summary(), indent=2))
    elif args.what == "ratings":
        print(json.dumps(evaluate.ratings_summary(), indent=2))


def cmd_serve(args):
    import uvicorn

    print(f"WorldWalk → http://{args.host}:{args.port}")
    uvicorn.run("worldwalk.server:app", host=args.host, port=args.port, reload=args.reload, log_level="warning")


# ---------------------------------------------------------------------------


def main(argv=None):
    p = argparse.ArgumentParser(prog="worldwalk", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    f = sub.add_parser("fetch", help="download panoramas from a source")
    f.add_argument("source", choices=["panoramax", "mapillary", "streetview", "synthetic"])
    f.add_argument("--place", help="named place (see `worldwalk places`)")
    f.add_argument("--bbox", help="min_lon,min_lat,max_lon,max_lat")
    f.add_argument("--country")
    f.add_argument("--max", type=int, default=60, help="max panoramas to add")
    f.add_argument("--min-spacing", type=float, default=120.0, help="metres between chosen panoramas")
    f.add_argument("--per-sequence", type=int, default=3, help="max panoramas per capture sequence")
    f.add_argument("--workers", type=int, default=8)
    f.add_argument("--seed", type=int, default=0)
    f.add_argument("--lat", type=float)
    f.add_argument("--lon", type=float)
    f.add_argument("--budget", type=int, default=60, help="Street View: max billed requests this run")
    f.set_defaults(func=cmd_fetch)

    i = sub.add_parser("import", help="import a folder of equirectangular images")
    i.add_argument("folder")
    i.add_argument("--place")
    i.add_argument("--country")
    i.add_argument("--limit", type=int)
    i.set_defaults(func=cmd_import)

    sub.add_parser("places", help="list named places").set_defaults(func=cmd_places)
    sub.add_parser("status", help="dataset summary").set_defaults(func=cmd_status)

    lv = sub.add_parser("level", help="estimate horizon-levelling rotations (vertical vanishing point)")
    lv.add_argument("--force", action="store_true")
    lv.add_argument("--max-angle", type=float, default=12.0)
    lv.set_defaults(func=cmd_level)

    e = sub.add_parser("embed", help="compute descriptors + view embeddings")
    e.add_argument("--models", default="dinov2", help="comma list: " + ",".join(
        ["dinov2", "dinov2-small", "siglip2", "clip", "embeddinggemma2", "gist", "colorhist", "tiny"]))
    e.add_argument("--views", type=int, default=config.N_VIEWS)
    e.add_argument("--fov", type=float, default=config.VIEW_FOV)
    e.add_argument("--force", action="store_true")
    e.set_defaults(func=cmd_embed)

    g = sub.add_parser("graph", help="build the transition graph for a model")
    g.add_argument("--model", default="dinov2", help="model name or comma list")
    g.add_argument("--k", type=int, default=16, help="edges kept per view node")
    g.add_argument("--candidates", type=int, default=48, help="embedding neighbours reranked per node")
    g.add_argument("--min-dist", type=float, default=150.0, help="don't connect panoramas closer than this (m)")
    g.add_argument("--weights", help='JSON, e.g. {"embed":0.5,"struct":0.2,"layout":0.2,"color":0.1}')
    g.set_defaults(func=cmd_graph)

    j = sub.add_parser("journey", help="plan a journey from the command line")
    j.add_argument("--model", default="dinov2")
    j.add_argument("--start")
    j.add_argument("--end")
    j.add_argument("--degrees", type=float, default=1000)
    j.add_argument("--width", type=float, default=60)
    j.add_argument("--out")
    j.add_argument("--bake", help="also render the long panorama to this image file")
    j.add_argument("--method", default="multiband")
    j.add_argument("--align", default="similarity")
    j.add_argument("--ppd", type=float, default=4.0, help="pixels per degree when baking")
    j.set_defaults(func=cmd_journey)

    b = sub.add_parser("bake", help="render a saved journey to one long panorama image")
    b.add_argument("journey")
    b.add_argument("out")
    b.add_argument("--method", default="multiband")
    b.add_argument("--align", default="similarity")
    b.add_argument("--ppd", type=float, default=4.0)
    b.set_defaults(func=cmd_bake)

    ev = sub.add_parser("eval", help="research evaluations")
    ev.add_argument("what", choices=["retrieval", "blending", "study", "ratings"])
    ev.add_argument("--models", default="dinov2,siglip2,clip,embeddinggemma2,gist,colorhist,tiny")
    ev.add_argument("--model", default="dinov2", help="graph used to sample transitions (blending)")
    ev.add_argument("--n", type=int, default=200)
    ev.add_argument("--k", type=int, default=5)
    ev.add_argument("--out", help="output directory for CSV/figures")
    ev.set_defaults(func=cmd_eval)

    s = sub.add_parser("serve", help="run the web app")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    s.add_argument("--reload", action="store_true")
    s.set_defaults(func=cmd_serve)

    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
