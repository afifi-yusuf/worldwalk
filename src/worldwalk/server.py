"""HTTP API + static web app.  Run with ``worldwalk serve``."""

from __future__ import annotations

import io
import json
import random
import threading
import time
import uuid
from functools import lru_cache

import numpy as np
from fastapi import Body, FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image

from . import config
from .embed import REGISTRY, TEXT_MODELS
from .embed.pipeline import available_models, load_embeddings
from .geometry import level_matrix, render_perspective
from .graph import PlanRequest, load_graph, plan_with_unique_panos, prompt_node_scores, summarize
from .journey import build_journey, pair_journey
from .render import ALIGN_MODES, SHADER_METHODS
from .store import Store, load_pano

app = FastAPI(title="WorldWalk", version="0.1.0")
JOURNEY_DIR = config.DATA_DIR / "journeys"

_store_lock = threading.Lock()
_state: dict = {"store": None, "graphs": {}, "emb": {}}


def store() -> Store:
    with _store_lock:
        if _state["store"] is None:
            _state["store"] = Store()
        return _state["store"]


def graph(model: str):
    if model not in _state["graphs"]:
        g = load_graph(model)
        if g is None:
            raise HTTPException(404, f"No graph for {model}. Run: worldwalk graph --model {model}")
        _state["graphs"][model] = g
    return _state["graphs"][model]


def embeddings(model: str):
    if model not in _state["emb"]:
        es = load_embeddings(model)
        if es is None:
            raise HTTPException(404, f"No embeddings for {model}. Run: worldwalk embed --models {model}")
        _state["emb"][model] = es
    return _state["emb"][model]


def graph_models() -> list[str]:
    if not config.GRAPH_DIR.exists():
        return []
    return sorted(p.stem for p in config.GRAPH_DIR.glob("*.npz"))


def default_graph_model() -> str:
    gm = graph_models()
    for pref in ("dinov2", "embeddinggemma2", "siglip2", "clip"):
        if pref in gm:
            return pref
    if gm:
        return gm[0]
    raise HTTPException(404, "No graph built yet. Run: worldwalk graph")


def text_models() -> list[str]:
    have = set(available_models())
    return [m for m in TEXT_MODELS if m in have]


@lru_cache(maxsize=256)
def _text_embedding(model: str, text: str) -> np.ndarray:
    from .embed import get_embedder

    return get_embedder(model).embed_text([text])[0]


def prompt_scores_for(text: str, model: str | None, g) -> tuple[np.ndarray, np.ndarray, str]:
    """Prompt similarity for every node of graph g -> (normalised, raw, model)."""
    tm = text_models()
    if not tm:
        raise HTTPException(400, "Prompts need a text-capable embedding (embeddinggemma2, siglip2 or clip). "
                                 "Run: worldwalk embed --models siglip2")
    model = model if model in tm else tm[0]
    es = embeddings(model)
    q = _text_embedding(model, text)
    sims = es.emb @ q  # (N, V)
    idx = es.index()
    raw = np.full((len(g.pano_ids), g.n_views), np.nan, np.float32)
    for i, pid in enumerate(g.pano_ids):
        j = idx.get(pid)
        if j is not None and es.n_views == g.n_views:
            raw[i] = sims[j]
    raw = raw.reshape(-1)
    fill = np.nanmin(raw) if np.isfinite(raw).any() else 0.0
    raw = np.nan_to_num(raw, nan=fill)
    return prompt_node_scores(raw), raw, model


# ---------------------------------------------------------------------------
# Catalogue
# ---------------------------------------------------------------------------


@app.get("/api/status")
def status():
    s = store()
    gm = graph_models()
    return {
        "panos": len(s),
        "cities": s.cities(),
        "sources": {src: sum(1 for p in s.all() if p.source == src) for src in sorted({p.source for p in s.all()})},
        "embeddings": available_models(),
        "graphs": gm,
        "graph_info": {m: summarize(graph(m)) for m in gm},
        "text_models": text_models(),
        "all_models": list(REGISTRY),
        "methods": list(SHADER_METHODS),
        "align_modes": list(ALIGN_MODES),
        "data_dir": str(config.DATA_DIR),
    }


@app.get("/api/panos")
def list_panos(in_graph: str | None = None):
    s = store()
    allowed = set(graph(in_graph).pano_ids) if in_graph else None
    return [
        {"id": p.id, "lat": p.lat, "lon": p.lon, "city": p.city, "country": p.country, "source": p.source}
        for p in s.all()
        if allowed is None or p.id in allowed
    ]


@app.get("/api/panos/{pid}")
def pano_info(pid: str):
    s = store()
    if pid not in s:
        raise HTTPException(404, "unknown pano")
    return s[pid].to_json()


def _file(path, max_age=86400):
    if not path.exists():
        raise HTTPException(404, "image missing")
    return FileResponse(path, media_type="image/jpeg", headers={"Cache-Control": f"public, max-age={max_age}"})


@app.get("/api/panos/{pid}/image")
def pano_image(pid: str):
    return _file(config.PANO_DIR / f"{pid}.jpg")


@app.get("/api/panos/{pid}/thumb")
def pano_thumb(pid: str):
    return _file(config.THUMB_DIR / f"{pid}.jpg")


@app.get("/api/panos/{pid}/view")
def pano_view(pid: str, yaw: float = 0.0, pitch: float = 0.0, fov: float = 90.0, w: int = 320, h: int = 240):
    s = store()
    if pid not in s:
        raise HTTPException(404, "unknown pano")
    w, h = min(w, 1024), min(h, 1024)
    img = render_perspective(load_pano(pid), yaw, pitch, fov, w, h, level_matrix(s[pid].level))
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="JPEG", quality=85)
    return Response(buf.getvalue(), media_type="image/jpeg", headers={"Cache-Control": "public, max-age=86400"})


@app.get("/api/random")
def random_pano(city: str | None = None, model: str | None = None, exclude_city: str | None = None):
    s = store()
    pool = graph(model or default_graph_model()).pano_ids
    pool = [p for p in pool if (city is None or s[p].city == city) and (exclude_city is None or s[p].city != exclude_city)]
    if not pool:
        raise HTTPException(404, "no panoramas match")
    return {"id": random.choice(pool)}


# ---------------------------------------------------------------------------
# Retrieval
# ---------------------------------------------------------------------------


@app.get("/api/neighbors/{pid}")
def neighbors(pid: str, model: str | None = None, k: int = 24, view: int | None = None):
    """Best outgoing transitions from a panorama in the graph."""
    g = graph(model or default_graph_model())
    s = store()
    pidx = g.pano_index()
    if pid not in pidx:
        raise HTTPException(404, "pano not in graph")
    base = pidx[pid] * g.n_views
    m = (g.src >= base) & (g.src < base + g.n_views)
    if view is not None:
        m &= g.src == base + view
    e = np.nonzero(m)[0]
    e = e[np.argsort(-g.quality[e])][:k]
    out = []
    for ei in e:
        to_p, to_v = g.split(int(g.dst[ei]))
        out.append({
            "view": int(g.src[ei] - base),
            "yaw": float(g.yaws[int(g.src[ei] - base)]),
            "to": to_p,
            "to_view": to_v,
            "to_yaw": float(g.yaws[to_v]),
            "city": s[to_p].city,
            "country": s[to_p].country,
            "quality": round(float(g.quality[ei]), 4),
            "sim": round(float(g.sim[ei]), 4),
            "struct": round(float(g.struct[ei]), 4),
            "layout": round(float(g.layout[ei]), 4),
            "color": round(float(g.color[ei]), 2),
        })
    return {"model": g.model, "pano": pid, "neighbors": out}


@app.get("/api/retrieve/{pid}")
def retrieve(pid: str, view: int = 0, models: str | None = None, k: int = 8, min_dist_m: float = 150.0):
    """Raw embedding nearest neighbours of one view, side by side per model."""
    from .geometry import haversine_m

    s = store()
    names = [m for m in (models.split(",") if models else available_models()) if m]
    res = {}
    for model in names:
        es = embeddings(model)
        idx = es.index()
        if pid not in idx:
            continue
        q = es.emb[idx[pid], view % es.n_views]
        sims = es.emb.reshape(-1, es.dim) @ q
        pano_of = np.repeat(np.arange(len(es.pano_ids)), es.n_views)
        me = s[pid]
        bad = pano_of == idx[pid]
        if me.lat is not None:
            lat = np.array([s[p].lat if p in s and s[p].lat is not None else np.nan for p in es.pano_ids])
            lon = np.array([s[p].lon if p in s and s[p].lon is not None else np.nan for p in es.pano_ids])
            d = np.nan_to_num(haversine_m(me.lat, me.lon, lat, lon), nan=np.inf)
            bad |= (d < min_dist_m)[pano_of]
        sims = np.where(bad, -np.inf, sims)
        top = np.argsort(-sims)[:k]
        res[model] = [
            {"pano": es.pano_ids[t // es.n_views], "view": int(t % es.n_views),
             "yaw": float(es.yaws[t % es.n_views]), "sim": round(float(sims[t]), 4),
             "city": s[es.pano_ids[t // es.n_views]].city}
            for t in top if np.isfinite(sims[t])
        ]
    return {"pano": pid, "view": view, "results": res}


@app.get("/api/search")
def search(q: str, model: str | None = None, k: int = 24):
    tm = text_models()
    if not tm:
        raise HTTPException(400, "No text-capable embeddings yet. Run: worldwalk embed --models siglip2")
    model = model if model in tm else tm[0]
    es = embeddings(model)
    s = store()
    sims = (es.emb @ _text_embedding(model, q)).reshape(-1)
    best_per_pano: dict[int, int] = {}
    for t in np.argsort(-sims):
        p = int(t // es.n_views)
        if p not in best_per_pano:
            best_per_pano[p] = int(t)
        if len(best_per_pano) >= k:
            break
    return {
        "model": model,
        "query": q,
        "results": [
            {"pano": es.pano_ids[p], "view": t % es.n_views, "yaw": float(es.yaws[t % es.n_views]),
             "score": round(float(sims[t]), 4), "city": s[es.pano_ids[p]].city if es.pano_ids[p] in s else None}
            for p, t in best_per_pano.items()
        ],
    }


# ---------------------------------------------------------------------------
# Journeys
# ---------------------------------------------------------------------------


def _save_journey(j: dict) -> dict:
    JOURNEY_DIR.mkdir(parents=True, exist_ok=True)
    (JOURNEY_DIR / f"{j['id']}.json").write_text(json.dumps(j))
    return j


@app.post("/api/journey")
def make_journey(body: dict = Body(...)):
    s = store()
    model = body.get("model") or default_graph_model()
    g = graph(model)
    start = body.get("start")
    if not start:
        start = random.choice(g.pano_ids)
    end = body.get("end") or None
    degrees = body.get("degrees", 1000)
    degrees = float(degrees) if degrees else None
    width = float(body.get("width", 60))
    prompt = (body.get("prompt") or "").strip()
    dest_prompt = (body.get("destination_prompt") or "").strip()
    waypoints = [w.strip() for w in body.get("waypoints") or [] if w and w.strip()]
    text_model = body.get("text_model")
    weights = body.get("weights") or None
    req_kw = dict(
        rot_pref=float(body.get("rot_pref", 150)),
        lead=float(body.get("lead", 120)),
        hop_cost=float(body.get("hop_cost", 0.05)),
        weights=weights,
    )
    used_text_model = None
    style_scores = None
    if prompt:
        style_scores, _, used_text_model = prompt_scores_for(prompt, text_model, g)

    legs: list[tuple[str | None, np.ndarray | None]] = []
    for w in waypoints:
        ds, _, used_text_model = prompt_scores_for(w, text_model, g)
        legs.append((None, ds))
    if end:
        legs.append((end, None))
    elif dest_prompt:
        ds, _, used_text_model = prompt_scores_for(dest_prompt, text_model, g)
        legs.append((None, ds))
    if not legs:
        raise HTTPException(400, "give an end panorama, a destination prompt or waypoints")

    t0 = time.time()
    stops: list = []
    edge_ids: list[int] = []
    cost = 0.0
    cur, entry = start, None
    visited: set[str] = set()
    per_leg_deg = degrees / len(legs) if degrees else None
    try:
        for leg_end, ds in legs:
            req = PlanRequest(
                start=cur,
                end=leg_end,
                degrees=per_leg_deg,
                prompt_scores=style_scores,
                prompt_weight=float(body.get("prompt_weight", 0.6)) if style_scores is not None else 0.0,
                dest_scores=ds,
                avoid=set(visited) - {cur},
                **req_kw,
            )
            pl = plan_with_unique_panos(g, req, init_entry_view=entry)
            leg_stops = pl.stops
            if stops:
                # Merge the junction pano: previous leg's arrival + this leg's departure.
                pid, e_view, _ = stops.pop()
                _, _, x_view = leg_stops[0]
                leg_stops = [(pid, e_view, x_view)] + leg_stops[1:]
            stops.extend(leg_stops)
            edge_ids.extend(pl.edge_ids)
            cost += pl.cost
            visited |= {st[0] for st in leg_stops}
            cur, entry = leg_stops[-1][0], leg_stops[-1][1]
    except ValueError as e:
        raise HTTPException(422, str(e))

    from .graph import Plan

    full = Plan(stops=stops, edge_ids=edge_ids, cost=cost, rotations=[])
    request = {k: v for k, v in body.items() if k != "weights"} | {"model": model, "text_model": used_text_model}
    j = build_journey(s, g, full, width=width, lead=req_kw["lead"], request=request,
                      with_flow=bool(body.get("flow", True)))
    j["stats"]["plan_seconds"] = round(time.time() - t0, 2)
    return _save_journey(j)


@app.get("/api/journey/{jid}")
def get_journey(jid: str):
    p = JOURNEY_DIR / f"{jid}.json"
    if not p.exists():
        raise HTTPException(404, "unknown journey")
    return JSONResponse(json.loads(p.read_text()))


@app.get("/api/journey/{jid}/strip.jpg")
def journey_strip(jid: str, method: str = "multiband", align: str = "similarity", color: bool = True,
                  ppd: float = 4.0, pitch: float = 50.0):
    """The whole journey as one long equirectangular image (for reports)."""
    from .render import METHODS, JourneyRenderer, Options

    p = JOURNEY_DIR / f"{jid}.json"
    if not p.exists():
        raise HTTPException(404, "unknown journey")
    if method not in METHODS or align not in ALIGN_MODES:
        raise HTTPException(400, "unknown method or alignment")
    j = json.loads(p.read_text())
    ppd = float(np.clip(ppd, 1.0, 8.0))
    pitch = float(np.clip(pitch, 10.0, 85.0))
    img = JourneyRenderer(j).render_strip(0, j["total_degrees"], ppd, -pitch, pitch,
                                          Options(method=method, align=align, color=color))
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="JPEG", quality=92)
    name = f"worldwalk-{jid}-{method}.jpg"
    return Response(buf.getvalue(), media_type="image/jpeg",
                    headers={"Content-Disposition": f'attachment; filename="{name}"'})


@app.get("/api/pair")
def pair(a: str, b: str, yaw_a: float = 0.0, yaw_b: float = 0.0, width: float = 60.0):
    s = store()
    if a not in s or b not in s:
        raise HTTPException(404, "unknown pano")
    return _save_journey(pair_journey(s, a, yaw_a, b, yaw_b, width))


# ---------------------------------------------------------------------------
# Ratings and the 2AFC study
# ---------------------------------------------------------------------------


def _append(path, rec: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(rec) + "\n")


@app.post("/api/ratings")
def rate(body: dict = Body(...)):
    if not 1 <= int(body.get("rating", 0)) <= 5:
        raise HTTPException(400, "rating must be 1..5")
    _append(config.RATINGS, {"t": time.time(), **body})
    return {"ok": True}


STUDY_CONDITIONS = [
    {"method": "cut", "align": "none", "color": False},
    {"method": "linear", "align": "none", "color": False},
    {"method": "cosine", "align": "none", "color": True},
    {"method": "multiband", "align": "none", "color": True},
    {"method": "multiband", "align": "similarity", "color": True},
    {"method": "seam_multiband", "align": "similarity", "color": True},
    {"method": "cosine", "align": "flow", "color": True},
]


@app.get("/api/study/next")
def study_next(model: str | None = None, top: float = 0.3):
    """A random good-ish transition rendered under two random conditions."""
    g = graph(model or default_graph_model())
    s = store()
    thresh = np.quantile(g.quality, 1 - top) if g.n_edges else 0
    cand = np.nonzero(g.quality >= thresh)[0]
    if not len(cand):
        raise HTTPException(404, "graph has no edges")
    e = int(random.choice(cand))
    a, va = g.split(int(g.src[e]))
    b, vb = g.split(int(g.dst[e]))
    j = pair_journey(s, a, float(g.yaws[va]), b, float(g.yaws[vb]))
    left, right = random.sample(STUDY_CONDITIONS, 2)
    return {"trial": uuid.uuid4().hex[:12], "journey": j, "left": left, "right": right, "edge": e, "model": g.model}


@app.post("/api/study")
def study_answer(body: dict = Body(...)):
    if body.get("choice") not in ("left", "right", "tie"):
        raise HTTPException(400, "choice must be left, right or tie")
    _append(config.STUDY, {"t": time.time(), **body})
    return {"ok": True}


@app.get("/api/study/stats")
def study_stats():
    from .evaluate import study_summary

    return study_summary()


# Static frontend last so /api wins.
if config.WEB_DIR.exists():
    app.mount("/", StaticFiles(directory=config.WEB_DIR, html=True), name="web")
