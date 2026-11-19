"""Research evaluations.

``eval_retrieval`` — *Does embedding similarity find views that blend well?*
    For random query views, each model retrieves its top-k views from other
    panoramas. Every (query, neighbour) pair is then scored with the full
    transition estimator (aligned structure NCC, gradient correlation, colour
    difference, seam cost). We report per-model mean blendability, the share
    of "good" transitions, a random-pair baseline, and Spearman correlation
    between raw embedding similarity and blendability.

``eval_blending`` — *Which blending method produces the fewest artefacts?*
    For transitions sampled from the graph, every blending condition is
    rendered on an equirectangular strip and scored with:
      ghosting        1 - max(local NCC(result, A), local NCC(result, B)) on
                      textured pixels: high when the blend looks like neither
                      source (double edges)
      seam_contrast   peak column-wise horizontal gradient in the window over
                      the median outside it: high for straight visible seams
      color_step      largest mean-colour jump between neighbouring 5° bins
                      (ΔE), relative to the same statistic outside the window
    and optionally (``perceptual=True``) the *perceptual jerk*: the largest
    DINOv2 distance between consecutive frames of a rotation sweep divided by
    the median step.

``study_summary`` / ``ratings_summary`` — human judgements collected by the
    web app (2AFC study page and the journey rating widget).
"""

from __future__ import annotations

import csv
import json
import math
import random
import time
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

from . import config
from .embed.pipeline import load_embeddings
from .geometry import haversine_m
from .store import Store
from .transitions import estimate_transition

GOOD_QUALITY = 0.6


def _spearman(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 3:
        return float("nan")
    ra = np.argsort(np.argsort(a))
    rb = np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def _bootstrap_ci(x, n=1000, seed=0):
    x = np.asarray(x, float)
    if len(x) < 2:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    means = [rng.choice(x, len(x)).mean() for _ in range(n)]
    return (float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5)))


def _out_dir(out: str | None, name: str) -> Path:
    d = Path(out) if out else config.DATA_DIR / "eval" / f"{name}_{time.strftime('%Y%m%d_%H%M%S')}"
    d.mkdir(parents=True, exist_ok=True)
    return d


def eval_retrieval(store: Store, models: list[str], n_queries: int = 200, k: int = 5, out: str | None = None,
                   min_dist_m: float = 150.0, n_random: int = 300, seed: int = 0) -> dict:
    sets = {m: load_embeddings(m) for m in models}
    missing = [m for m, es in sets.items() if es is None]
    if missing:
        print(f"skipping models without embeddings: {', '.join(missing)}")
    sets = {m: es for m, es in sets.items() if es is not None}
    if not sets:
        raise SystemExit("no embeddings to evaluate")
    common = set.intersection(*(set(es.pano_ids) for es in sets.values())) & set(store.ids())
    common = sorted(common)
    V = next(iter(sets.values())).n_views
    rng = random.Random(seed)
    queries = [(rng.choice(common), rng.randrange(V)) for _ in range(n_queries)]
    lat = {p: store[p].lat for p in common}
    lon = {p: store[p].lon for p in common}
    seq = {p: store[p].sequence for p in common}
    yaws = next(iter(sets.values())).yaws

    def valid(q, c):
        if q == c or (seq[q] and seq[q] == seq[c]):
            return False
        if None not in (lat[q], lon[q], lat[c], lon[c]):
            return haversine_m(lat[q], lon[q], lat[c], lon[c]) >= min_dist_m
        return True

    rows = []
    cache: dict = {}

    def score(a, va, b, vb):
        key = (a, va, b, vb)
        if key not in cache:
            cache[key] = estimate_transition(store, a, float(yaws[va]), b, float(yaws[vb]), with_flow=False)["scores"]
        return cache[key]

    for m, es in sets.items():
        idx = es.index()
        sub = np.array([idx[p] for p in common])
        flat = es.emb[sub].reshape(-1, es.dim)
        for q, vq in tqdm(queries, desc=f"retrieval {m}"):
            qv = es.emb[idx[q], vq]
            sims = flat @ qv
            order = np.argsort(-sims)
            got = 0
            for t in order:
                c, vc = common[t // V], int(t % V)
                if not valid(q, c):
                    continue
                sc = score(q, vq, c, vc)
                rows.append({"model": m, "query": q, "qview": vq, "cand": c, "cview": vc, "rank": got,
                             "sim": float(sims[t]), **sc})
                got += 1
                if got >= k:
                    break
    # Random baseline + similarity-vs-quality correlation on random pairs.
    rand_pairs = []
    while len(rand_pairs) < n_random:
        a, b = rng.choice(common), rng.choice(common)
        if valid(a, b):
            rand_pairs.append((a, rng.randrange(V), b, rng.randrange(V)))
    rand_scores = [score(*p) for p in tqdm(rand_pairs, desc="random pairs")]
    for (a, va, b, vb), sc in zip(rand_pairs, rand_scores):
        rows.append({"model": "random", "query": a, "qview": va, "cand": b, "cview": vb, "rank": -1, "sim": float("nan"), **sc})

    summary = {}
    for m in list(sets) + ["random"]:
        r = [x for x in rows if x["model"] == m]
        qual = np.array([x["quality"] for x in r])
        summary[m] = {
            "n": len(r),
            "quality_mean": float(qual.mean()),
            "quality_ci95": _bootstrap_ci(qual),
            "good_rate": float((qual >= GOOD_QUALITY).mean()),
            "ncc_window": float(np.mean([x["ncc_window"] for x in r])),
            "grad_corr": float(np.mean([x["grad_corr"] for x in r])),
            "color_de": float(np.mean([x["color_de"] for x in r])),
            "seam_cost": float(np.mean([x["seam_cost"] for x in r])),
        }
        if m in sets:
            es = sets[m]
            idx = es.index()
            sims = [float(es.emb[idx[a], va] @ es.emb[idx[b], vb]) for a, va, b, vb in rand_pairs]
            summary[m]["spearman_sim_vs_quality_random_pairs"] = _spearman(sims, rand_scores and [s["quality"] for s in rand_scores])

    d = _out_dir(out, "retrieval")
    with (d / "pairs.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    (d / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\n{'model':16s} {'quality':>8s} {'95% CI':>17s} {'good%':>6s} {'ncc':>6s} {'grad':>6s} {'ΔE':>6s} {'ρ(sim,q)':>9s}")
    for m, s in sorted(summary.items(), key=lambda kv: -kv[1]["quality_mean"]):
        ci = s["quality_ci95"]
        rho = s.get("spearman_sim_vs_quality_random_pairs", float("nan"))
        print(f"{m:16s} {s['quality_mean']:8.3f} [{ci[0]:.3f}, {ci[1]:.3f}] {100 * s['good_rate']:5.1f}% "
              f"{s['ncc_window']:6.3f} {s['grad_corr']:6.3f} {s['color_de']:6.1f} {rho:9.3f}")
    print(f"\nwrote {d}")
    return summary


BLEND_CONDITIONS = [
    {"method": "cut", "align": "none", "color": False},
    {"method": "linear", "align": "none", "color": False},
    {"method": "cosine", "align": "none", "color": False},
    {"method": "cosine", "align": "none", "color": True},
    {"method": "multiband", "align": "none", "color": True},
    {"method": "pyramid", "align": "none", "color": True},
    {"method": "seam", "align": "similarity", "color": True},
    {"method": "multiband", "align": "similarity", "color": True},
    {"method": "seam_multiband", "align": "similarity", "color": True},
    {"method": "cosine", "align": "flow", "color": True},
    {"method": "poisson", "align": "similarity", "color": True},
]


def _gray(img):
    return cv2.cvtColor((np.clip(img, 0, 1) * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32) / 255


def _local_ncc(a, b, sigma=3.0):
    mu_a, mu_b = cv2.GaussianBlur(a, (0, 0), sigma), cv2.GaussianBlur(b, (0, 0), sigma)
    va = cv2.GaussianBlur(a * a, (0, 0), sigma) - mu_a ** 2
    vb = cv2.GaussianBlur(b * b, (0, 0), sigma) - mu_b ** 2
    cov = cv2.GaussianBlur(a * b, (0, 0), sigma) - mu_a * mu_b
    return cov / np.sqrt(np.maximum(va, 1e-6) * np.maximum(vb, 1e-6)), va, vb


def blend_metrics(A, B, R, x, width) -> dict:
    ga, gb, gr = _gray(A), _gray(B), _gray(R)
    win = np.abs(x) < width / 2
    ncc_a, va, _ = _local_ncc(gr, ga)
    ncc_b, _, vb = _local_ncc(gr, gb)
    textured = win & ((va > 4e-4) | (vb > 4e-4))
    ghost = float(np.mean(1 - np.maximum(ncc_a, ncc_b)[textured])) if textured.any() else 0.0
    lab = cv2.cvtColor(np.clip(R, 0, 1).astype(np.float32), cv2.COLOR_RGB2LAB)
    gx = np.abs(np.diff(lab[..., 0], axis=1))
    col = gx.mean(axis=0)
    xc = x[0, 1:]
    inside, outside = np.abs(xc) < width / 2, np.abs(xc) >= width / 2
    seam_contrast = float(col[inside].max() / (np.median(col[outside]) + 1e-6)) if inside.any() and outside.any() else 0.0
    xb = x[0]
    bins = np.arange(xb.min(), xb.max() + 5, 5.0)
    means = np.array([lab[:, (xb >= b0) & (xb < b0 + 5)].reshape(-1, 3).mean(0)
                      for b0 in bins[:-1] if ((xb >= b0) & (xb < b0 + 5)).any()])
    steps = np.linalg.norm(np.diff(means, axis=0), axis=1)
    centres = bins[:-1][: len(means)][1:]
    w_in = np.abs(centres) < width / 2
    color_step = float(steps[w_in].max() / (np.median(steps[~w_in]) + 0.5)) if w_in.any() and (~w_in).any() else 0.0
    return {"ghosting": ghost, "seam_contrast": seam_contrast, "color_step": color_step}


def eval_blending(store: Store, model: str = "dinov2", n: int = 40, out: str | None = None, perceptual: bool = False,
                  seed: int = 0, conditions: list[dict] | None = None) -> dict:
    from .graph import load_graph
    from .journey import pair_journey
    from .render import JourneyRenderer, Options

    g = load_graph(model)
    if g is None:
        raise SystemExit(f"no graph for {model}")
    conditions = conditions or BLEND_CONDITIONS
    rng = np.random.default_rng(seed)
    good = np.nonzero(g.quality >= np.median(g.quality))[0]
    edges = rng.choice(good, size=min(n, len(good)), replace=False)
    emb = None
    if perceptual:
        from .embed import get_embedder

        emb = get_embedder("dinov2-small")
    rows = []
    for e in tqdm(edges, desc="blending"):
        a, va = g.split(int(g.src[e]))
        b, vb = g.split(int(g.dst[e]))
        j = pair_journey(store, a, float(g.yaws[va]), b, float(g.yaws[vb]))
        r = JourneyRenderer(j)
        t = j["transitions"][0]
        for c in conditions:
            opt = Options(method=c["method"], align=c["align"], color=c["color"])
            A, B, R, x, _ = r.transition_layers(0, opt=opt)
            m = blend_metrics(A, B, R, x, t["width"])
            if emb is not None:
                yaws = np.arange(t["center"] - 70, t["center"] + 71, 4.0)
                frames = [r.render_view(float(y), 0, 90, 224, 224, opt) for y in yaws]
                f = emb.embed_images(frames)
                steps = 1 - (f[1:] * f[:-1]).sum(1)
                m["perceptual_jerk"] = float(steps.max() / (np.median(steps) + 1e-6))
            rows.append({"edge": int(e), "a": a, "b": b, "quality": t["scores"]["quality"],
                         "condition": f"{c['method']}|{c['align']}|{'color' if c['color'] else 'nocolor'}", **m})
    d = _out_dir(out, "blending")
    with (d / "metrics.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    keys = [k for k in ("ghosting", "seam_contrast", "color_step", "perceptual_jerk") if k in rows[0]]
    summary = {}
    for cond in dict.fromkeys(r["condition"] for r in rows):
        rr = [r for r in rows if r["condition"] == cond]
        summary[cond] = {k: float(np.mean([r[k] for r in rr])) for k in keys} | {"n": len(rr)}
    (d / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\n{'condition':38s} " + " ".join(f"{k:>15s}" for k in keys) + "   (lower is better)")
    for cond, s in summary.items():
        print(f"{cond:38s} " + " ".join(f"{s[k]:15.3f}" for k in keys))
    print(f"\nwrote {d}")
    return summary


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def _cond(c: dict) -> str:
    return f"{c['method']}|{c['align']}|{'color' if c['color'] else 'nocolor'}"


def study_summary() -> dict:
    """Win rates and Bradley-Terry strengths from 2AFC answers."""
    recs = _read_jsonl(config.STUDY)
    conds: dict[str, dict] = {}
    pairs: dict[tuple[str, str], float] = {}
    for r in recs:
        l, rt = _cond(r["left"]), _cond(r["right"])
        for c in (l, rt):
            conds.setdefault(c, {"wins": 0.0, "losses": 0.0, "ties": 0, "n": 0})
        if r["choice"] == "tie":
            w, lo, half = l, rt, True
        else:
            w, lo, half = (l, rt, False) if r["choice"] == "left" else (rt, l, False)
        if half:
            conds[l]["ties"] += 1
            conds[rt]["ties"] += 1
            conds[l]["wins"] += 0.5
            conds[rt]["wins"] += 0.5
            conds[l]["losses"] += 0.5
            conds[rt]["losses"] += 0.5
            pairs[(l, rt)] = pairs.get((l, rt), 0) + 0.5
            pairs[(rt, l)] = pairs.get((rt, l), 0) + 0.5
        else:
            conds[w]["wins"] += 1
            conds[lo]["losses"] += 1
            pairs[(w, lo)] = pairs.get((w, lo), 0) + 1
        conds[l]["n"] += 1
        conds[rt]["n"] += 1
    names = list(conds)
    strength = {c: 1.0 for c in names}
    for _ in range(200):  # Bradley-Terry via minorise-maximise
        new = {}
        for i in names:
            wins = sum(pairs.get((i, j), 0) for j in names if j != i)
            denom = sum((pairs.get((i, j), 0) + pairs.get((j, i), 0)) / (strength[i] + strength[j])
                        for j in names if j != i)
            new[i] = wins / denom if denom > 0 else strength[i]
        tot = sum(new.values()) or 1.0
        strength = {k: v * len(names) / tot for k, v in new.items()}
    out = {
        c: {**v, "win_rate": v["wins"] / max(v["n"], 1), "bt_strength": round(strength[c], 4)}
        for c, v in sorted(conds.items(), key=lambda kv: -strength[kv[0]])
    }
    return {"n_judgements": len(recs), "conditions": out}


def ratings_summary() -> dict:
    recs = _read_jsonl(config.RATINGS)
    by: dict[str, list[int]] = {}
    for r in recs:
        key = f"{r.get('method')}|{r.get('align')}|{'color' if r.get('color') else 'nocolor'}"
        by.setdefault(key, []).append(int(r["rating"]))
    corr = {}
    for metric in ("quality", "ncc_window", "grad_corr", "color_de", "seam_cost", "graph_quality", "sim"):
        xs = [(r["scores"].get(metric), r["rating"]) for r in recs if isinstance(r.get("scores"), dict)
              and r["scores"].get(metric) is not None]
        if len(xs) >= 5:
            corr[metric] = _spearman([x[0] for x in xs], [x[1] for x in xs])
    return {
        "n_ratings": len(recs),
        "by_condition": {k: {"n": len(v), "mean": float(np.mean(v))} for k, v in by.items()},
        "spearman_rating_vs_scores": corr,
    }
