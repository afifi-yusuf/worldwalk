"""Transition graph over (panorama, view) nodes, and journey planning.

Graph
-----
Node ``v = pano_index * V + view_index``. A directed *transition edge*
``u -> v`` means: while facing view u of one panorama, cross-fade into view v
of another. Edges come from embedding k-NN (cosine), excluding the same
panorama, the same capture sequence and panoramas closer than
``min_dist_m``; they are then reranked with cheap pixel descriptors. Each edge
stores every component score so the weighting can be studied afterwards.

Planning
--------
A journey alternates transitions and rotations. To enforce "after entering a
panorama you must rotate at least ``min_rot`` degrees before leaving it" we
search over two copies of every node: ``in(v)`` (just arrived facing v) and
``out(v)`` (about to leave facing v). Transition edges go out -> in, rotation
edges in -> out within one panorama.

To hit a requested total rotation (720 degrees, 2000 degrees, ...) we run a
layered Bellman-Ford DP: layer t holds the cheapest way to reach every node
with exactly t transitions. We then pick the layer whose path length best
matches the target. Prompts add per-node costs (and can define the
destination), so "Paris to Tokyo through snowy mountains" is just a cost
change.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from . import config
from .descriptors import load_descriptors, pair_scores
from .embed.pipeline import EmbeddingSet, load_embeddings
from .geometry import haversine_m
from .store import Store

DEFAULT_WEIGHTS = {"embed": 0.5, "struct": 0.2, "layout": 0.2, "color": 0.1}


@dataclass
class Graph:
    model: str
    pano_ids: list[str]
    n_views: int
    yaws: np.ndarray
    src: np.ndarray
    dst: np.ndarray
    sim: np.ndarray
    sim_rank: np.ndarray
    struct: np.ndarray
    color: np.ndarray
    layout: np.ndarray
    quality: np.ndarray
    params: dict = field(default_factory=dict)

    @property
    def n_nodes(self) -> int:
        return len(self.pano_ids) * self.n_views

    @property
    def n_edges(self) -> int:
        return len(self.src)

    def pano_index(self) -> dict[str, int]:
        return {p: i for i, p in enumerate(self.pano_ids)}

    def node(self, pano_id: str, view: int) -> int:
        return self.pano_index()[pano_id] * self.n_views + view

    def split(self, node: int) -> tuple[str, int]:
        return self.pano_ids[node // self.n_views], int(node % self.n_views)

    def reweight(self, weights: dict[str, float]) -> np.ndarray:
        return combine_quality(self.sim_rank, self.struct, self.color, self.layout, weights)

    def save(self) -> None:
        config.GRAPH_DIR.mkdir(parents=True, exist_ok=True)
        np.savez(
            graph_path(self.model),
            pano_ids=np.array(self.pano_ids),
            n_views=np.int64(self.n_views),
            yaws=self.yaws,
            src=self.src,
            dst=self.dst,
            sim=self.sim,
            sim_rank=self.sim_rank,
            struct=self.struct,
            color=self.color,
            layout=self.layout,
            quality=self.quality,
            params=np.array(repr(self.params)),
        )


def graph_path(model: str):
    return config.GRAPH_DIR / f"{model}.npz"


def load_graph(model: str) -> Graph | None:
    p = graph_path(model)
    if not p.exists():
        return None
    z = np.load(p, allow_pickle=False)
    import ast

    return Graph(
        model=model,
        pano_ids=[str(x) for x in z["pano_ids"]],
        n_views=int(z["n_views"]),
        yaws=z["yaws"],
        src=z["src"],
        dst=z["dst"],
        sim=z["sim"],
        sim_rank=z["sim_rank"],
        struct=z["struct"],
        color=z["color"],
        layout=z["layout"],
        quality=z["quality"],
        params=ast.literal_eval(str(z["params"])),
    )


def combine_quality(sim_rank, struct, color, layout, weights: dict[str, float]) -> np.ndarray:
    w = {**DEFAULT_WEIGHTS, **(weights or {})}
    total = sum(abs(v) for v in w.values()) or 1.0
    q = (
        w["embed"] * sim_rank
        + w["struct"] * (np.clip(struct, -1, 1) + 1) / 2
        + w["layout"] * (np.clip(layout, -1, 1) + 1) / 2
        + w["color"] * np.exp(-np.asarray(color) / 25.0)
    ) / total
    return np.clip(q, 0, 1).astype(np.float32)


def build_graph(
    model: str,
    store: Store,
    k: int = 16,
    candidates: int = 48,
    min_dist_m: float = 150.0,
    per_pano_pair: int = 2,
    weights: dict | None = None,
    chunk: int = 2048,
) -> Graph:
    es: EmbeddingSet | None = load_embeddings(model)
    if es is None:
        raise SystemExit(f"No embeddings for {model}. Run: worldwalk embed --models {model}")
    desc = load_descriptors()
    if desc is None:
        raise SystemExit("No descriptors. Run: worldwalk embed (descriptors are computed alongside)")
    # Keep only panos present everywhere, in embedding order.
    dindex = {p: i for i, p in enumerate(desc["pano_ids"])}
    keep = [i for i, p in enumerate(es.pano_ids) if p in dindex and p in store]
    pano_ids = [es.pano_ids[i] for i in keep]
    emb = es.emb[keep]
    N, V, D = emb.shape
    flat = emb.reshape(N * V, D)
    tiny = desc["tiny"][[dindex[p] for p in pano_ids]].reshape(N * V, *desc["tiny"].shape[2:])
    lay = desc["layout"][[dindex[p] for p in pano_ids]].reshape(N * V, *desc["layout"].shape[2:])

    meta = [store[p] for p in pano_ids]
    lat = np.array([m.lat if m.lat is not None else np.nan for m in meta])
    lon = np.array([m.lon if m.lon is not None else np.nan for m in meta])
    seq_codes = {s: i for i, s in enumerate(sorted({m.sequence for m in meta if m.sequence}))}
    seq = np.array([seq_codes.get(m.sequence, -1 - i) for i, m in enumerate(meta)])
    node_pano = np.repeat(np.arange(N), V)

    cand_k = min(candidates, N * V - V)
    srcs, dsts, sims = [], [], []
    for start in range(0, N * V, chunk):
        q = flat[start : start + chunk]
        s = q @ flat.T  # (c, N*V)
        qp = node_pano[start : start + chunk]
        bad = qp[:, None] == node_pano[None, :]
        bad |= seq[qp][:, None] == seq[node_pano][None, :]
        if min_dist_m > 0:
            d = haversine_m(lat[qp][:, None], lon[qp][:, None], lat[node_pano][None, :], lon[node_pano][None, :])
            bad |= np.nan_to_num(d, nan=np.inf) < min_dist_m
        s = np.where(bad, -np.inf, s)
        idx = np.argpartition(-s, cand_k - 1, axis=1)[:, :cand_k]
        val = np.take_along_axis(s, idx, axis=1)
        ok = np.isfinite(val)
        rows = np.repeat(np.arange(start, start + len(q)), cand_k).reshape(len(q), cand_k)
        srcs.append(rows[ok])
        dsts.append(idx[ok])
        sims.append(val[ok])
    src = np.concatenate(srcs).astype(np.int32)
    dst = np.concatenate(dsts).astype(np.int32)
    sim = np.concatenate(sims).astype(np.float32)

    # Rerank with pixel descriptors.
    struct = np.empty(len(src), np.float32)
    color = np.empty(len(src), np.float32)
    layout = np.empty(len(src), np.float32)
    for i in range(0, len(src), 50000):
        sl = slice(i, i + 50000)
        sc = pair_scores(tiny[src[sl]], tiny[dst[sl]], lay[src[sl]], lay[dst[sl]])
        struct[sl], color[sl], layout[sl] = sc["struct"], sc["color"], sc["layout"]
    order = np.argsort(sim)
    sim_rank = np.empty_like(sim)
    sim_rank[order] = (np.arange(len(sim)) + 0.5) / len(sim)
    quality = combine_quality(sim_rank, struct, color, layout, weights or {})

    # Keep the best k per source node, and at most per_pano_pair per (src pano, dst pano).
    order = np.lexsort((-quality, src))
    keep_mask = np.zeros(len(src), bool)
    count_node: dict[int, int] = {}
    count_pair: dict[tuple[int, int], int] = {}
    for e in order:
        s, d = int(src[e]), int(dst[e])
        if count_node.get(s, 0) >= k:
            continue
        pair = (s // V, d // V)
        if count_pair.get(pair, 0) >= per_pano_pair:
            continue
        keep_mask[e] = True
        count_node[s] = count_node.get(s, 0) + 1
        count_pair[pair] = count_pair.get(pair, 0) + 1

    g = Graph(
        model=model,
        pano_ids=pano_ids,
        n_views=V,
        yaws=es.yaws,
        src=src[keep_mask],
        dst=dst[keep_mask],
        sim=sim[keep_mask],
        sim_rank=sim_rank[keep_mask],
        struct=struct[keep_mask],
        color=color[keep_mask],
        layout=layout[keep_mask],
        quality=quality[keep_mask],
        params={"k": k, "candidates": candidates, "min_dist_m": min_dist_m, "per_pano_pair": per_pano_pair,
                "weights": {**DEFAULT_WEIGHTS, **(weights or {})}},
    )
    g.save()
    return g


# ---------------------------------------------------------------------------
# Planning
# ---------------------------------------------------------------------------


@dataclass
class PlanRequest:
    start: str
    end: str | None = None
    degrees: float | None = 1000.0  # None -> best path of any length
    rot_pref: float = 150.0  # preferred rotation inside each panorama
    rot_min: float = 90.0
    rot_max: float = 315.0
    lead: float = 120.0  # rotation before the first / after the last transition
    hop_cost: float = 0.05
    rot_weight: float = 0.15
    prompt_scores: np.ndarray | None = None  # (N*V,) in [0, 1], aligned with graph nodes
    prompt_weight: float = 0.0
    dest_scores: np.ndarray | None = None  # (N*V,) sink scores when no end pano is given
    weights: dict | None = None
    max_hops: int = 40
    avoid: set[str] = field(default_factory=set)  # panos that may not be used


@dataclass
class Plan:
    # [(pano_id, entry_view | None, exit_view | None)]
    stops: list[tuple[str, int | None, int | None]]
    edge_ids: list[int]
    cost: float
    rotations: list[float]

    @property
    def n_transitions(self) -> int:
        return len(self.edge_ids)


def _rotation_shifts(V: int, rot_min: float, rot_max: float) -> list[int]:
    step = 360.0 / V
    return [s for s in range(1, V) if rot_min - 1e-6 <= s * step <= rot_max + 1e-6]


def plan(g: Graph, req: PlanRequest, init_entry_view: int | None = None) -> Plan:
    """Layered DP over transitions; see module docstring."""
    V = g.n_views
    N = len(g.pano_ids)
    n = N * V
    pidx = g.pano_index()
    if req.start not in pidx:
        raise ValueError(f"start pano {req.start} is not in the {g.model} graph")
    s_p = pidx[req.start]
    e_p = pidx.get(req.end) if req.end else None
    if req.end and e_p is None:
        raise ValueError(f"end pano {req.end} is not in the {g.model} graph")

    quality = g.reweight(req.weights) if req.weights else g.quality
    cost_e = (1.0 - quality) + req.hop_cost
    if req.prompt_scores is not None and req.prompt_weight > 0:
        cost_e = cost_e + req.prompt_weight * (1.0 - req.prompt_scores[g.dst])
    # Transitions may not enter the start pano or avoided panos.
    banned = np.zeros(N, bool)
    banned[s_p] = True
    for a in req.avoid:
        if a in pidx:
            banned[pidx[a]] = True
    valid_e = ~banned[g.dst // V]
    src, dst, cost_e = g.src[valid_e], g.dst[valid_e], cost_e[valid_e]
    edge_ids = np.nonzero(valid_e)[0]

    step = 360.0 / V
    shifts = _rotation_shifts(V, req.rot_min, req.rot_max)
    rot_cost = {s: req.rot_weight * ((s * step - req.rot_pref) / 180.0) ** 2 for s in shifts}
    if req.prompt_scores is not None and req.prompt_weight > 0:
        exit_prompt = req.prompt_weight * 0.5 * (1.0 - req.prompt_scores)
    else:
        exit_prompt = np.zeros(n)

    INF = np.inf
    dist_out = np.full(n, INF)
    if init_entry_view is None:
        dist_out[s_p * V : (s_p + 1) * V] = 0.0
    else:
        for s in shifts:
            k = (init_entry_view + s) % V
            dist_out[s_p * V + k] = rot_cost[s]

    if e_p is not None:
        sink_nodes = np.arange(e_p * V, (e_p + 1) * V)
        sink_cost = np.zeros(V)
    else:
        if req.dest_scores is None:
            raise ValueError("need an end pano or destination prompt scores")
        ds = req.dest_scores.copy()
        ds[s_p * V : (s_p + 1) * V] = -1
        sink_nodes = np.argsort(-ds)[:24]
        sink_cost = 2.0 * (1.0 - np.clip(ds[sink_nodes], 0, 1))
    is_sink_pano = np.zeros(N, bool)
    is_sink_pano[np.unique(sink_nodes // V)] = True

    max_hops = req.max_hops
    if req.degrees:
        max_hops = min(max_hops, int(max(0.0, req.degrees - 2 * req.lead) / req.rot_min) + 3)
    max_hops = max(max_hops, 1)

    pred_in: list[np.ndarray] = []  # per layer: edge index (into src/dst) used to reach in(v)
    pred_out: list[np.ndarray] = []  # per layer: rotation shift used to reach out(w)
    finals: list[tuple[float, int, int]] = []  # (cost, layer, sink node)
    eidx = np.arange(len(src))

    for t in range(1, max_hops + 1):
        cand = dist_out[src] + cost_e
        dist_in = np.full(n, INF)
        np.minimum.at(dist_in, dst, cand)
        best_edge = np.full(n, -1, np.int64)
        hit = np.isfinite(cand) & (cand == dist_in[dst])
        best_edge[dst[hit]] = eidx[hit]
        pred_in.append(best_edge)

        sc = dist_in[sink_nodes] + sink_cost
        j = int(np.argmin(sc))
        if np.isfinite(sc[j]):
            finals.append((float(sc[j]), t, int(sink_nodes[j])))

        # Sink panos are terminal: don't route through them.
        din = dist_in.copy()
        din[np.repeat(is_sink_pano, V)] = INF
        din = din.reshape(N, V)
        new_out = np.full((N, V), INF)
        arg = np.zeros((N, V), np.int64)
        for s in shifts:
            c = np.roll(din, s, axis=1) + rot_cost[s]
            better = c < new_out
            new_out[better] = c[better]
            arg[better] = s
        dist_out = new_out.reshape(-1) + exit_prompt
        pred_out.append(arg.reshape(-1))
        if not np.isfinite(dist_out).any():
            break

    if not finals:
        raise ValueError("no path found; try a larger --k when building the graph or a different start/end")

    def reconstruct(layer: int, sink: int) -> tuple[list, list[int], list[float]]:
        stops_rev: list[tuple[str, int | None, int | None]] = []
        used: list[int] = []
        rots: list[float] = []
        node_in = sink
        p, view_in = g.split(node_in)
        stops_rev.append((p, view_in, None))
        for t in range(layer, 0, -1):
            e = int(pred_in[t - 1][node_in])
            if e < 0:
                raise RuntimeError("broken predecessor chain")
            used.append(int(edge_ids[e]))
            node_out = int(src[e])
            p_out, view_out = g.split(node_out)
            if t == 1:
                stops_rev.append((p_out, init_entry_view, view_out))
                break
            shift = int(pred_out[t - 2][node_out])
            view_entry = (view_out - shift) % V
            rots.append(shift * step)
            node_in = (node_out // V) * V + view_entry
            stops_rev.append((p_out, view_entry, view_out))
        return list(reversed(stops_rev)), list(reversed(used)), list(reversed(rots))

    options = []
    for c, layer, sink in finals:
        stops, used, rots = reconstruct(layer, sink)
        total_deg = 2 * req.lead + sum(rots)
        repeats = len(stops) - len({s[0] for s in stops})
        if req.degrees:
            mismatch = abs(total_deg - req.degrees) / max(req.degrees, 1.0)
            score = c / max(layer, 1) + 2.0 * mismatch
        else:
            score = c
        # The DP can't see which panoramas a path already used, so it pads
        # hop counts with loops; prefer loop-free layers.
        score += 1.0 * repeats
        options.append((score, c, stops, used, rots))
    _, c, stops, used, rots = min(options, key=lambda o: o[0])
    return Plan(stops=stops, edge_ids=used, cost=c, rotations=rots)


def _repeated(pl: Plan) -> set[str]:
    seen: set[str] = set()
    dups: set[str] = set()
    for pid, _, _ in pl.stops:
        (dups if pid in seen else seen).add(pid)
    return dups


def remove_loops(pl: Plan) -> Plan:
    """Cut A..A loops out of a path, keeping A's first entry and last exit.

    Always valid: if the merged rotation inside A is too short, the journey
    layout adds a full turn.
    """
    stops, edges = list(pl.stops), list(pl.edge_ids)
    i = 0
    while i < len(stops):
        pid = stops[i][0]
        j = max(k for k in range(len(stops)) if stops[k][0] == pid)
        if j > i:
            stops = stops[:i] + [(pid, stops[i][1], stops[j][2])] + stops[j + 1 :]
            edges = edges[:i] + edges[j:]
        i += 1
    return Plan(stops=stops, edge_ids=edges, cost=pl.cost, rotations=[])


def plan_with_unique_panos(g: Graph, req: PlanRequest, tries: int = 4, **kw) -> Plan:
    """Plan, re-planning without repeated panoramas; finally cut any loops."""
    avoid = set(req.avoid)
    first: Plan | None = None
    for _ in range(tries):
        req.avoid = avoid
        try:
            pl = plan(g, req, **kw)
        except ValueError:
            if first is None:
                raise
            break
        dups = _repeated(pl)
        if not dups:
            return pl
        first = first or pl
        banned = dups - {req.start, req.end}
        if not banned:
            break
        avoid = avoid | banned
    assert first is not None
    return remove_loops(first)


def prompt_node_scores(sims: np.ndarray) -> np.ndarray:
    """Map raw text-image cosine similarities to [0, 1] via robust z-scores."""
    med = np.median(sims)
    spread = np.percentile(sims, 99) - med
    z = (sims - med) / max(spread, 1e-6)
    return np.clip(z, 0, 1).astype(np.float32)


def geodesic_km(store: Store, a: str, b: str) -> float | None:
    pa, pb = store[a], store[b]
    if None in (pa.lat, pa.lon, pb.lat, pb.lon):
        return None
    return float(haversine_m(pa.lat, pa.lon, pb.lat, pb.lon) / 1000.0)


def summarize(g: Graph) -> dict:
    deg = np.bincount(g.src // g.n_views, minlength=len(g.pano_ids))
    return {
        "model": g.model,
        "panos": len(g.pano_ids),
        "nodes": g.n_nodes,
        "edges": g.n_edges,
        "mean_out_degree_per_pano": float(deg.mean()) if len(deg) else 0.0,
        "quality_mean": float(g.quality.mean()) if g.n_edges else math.nan,
        "params": g.params,
    }
