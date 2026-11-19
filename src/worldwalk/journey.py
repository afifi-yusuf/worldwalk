"""Turn a planned path into a journey spec the viewer can render.

Layout on the unbounded *global yaw* axis Φ (degrees):

* the user starts at Φ = 0 inside panorama 0;
* transition i is centred at Φ = C_i, where panorama i hands over to i + 1;
* panorama i is sampled at local yaw ``Φ + offset_i``;
* C_0 = lead, and C_i = C_{i-1} + r_i, where r_i is the rotation inside
  panorama i from its entry yaw to its exit yaw (plus 360 if the windows would
  otherwise overlap);
* the journey ends ``lead`` degrees after the last transition. The last
  panorama keeps going if the user keeps turning.
"""

from __future__ import annotations

import time
import uuid

import numpy as np

from .graph import Graph, Plan
from .store import Store
from .transitions import estimate_transition


def pano_meta(store: Store, pid: str) -> dict:
    p = store[pid]
    return {
        "pano": pid,
        "source": p.source,
        "city": p.city,
        "country": p.country,
        "lat": p.lat,
        "lon": p.lon,
        "heading": p.heading,
        "captured_at": p.captured_at,
        "camera": p.camera,
        "creator": p.creator,
        "license": p.license,
        "level": p.level,
    }


def layout(transitions: list[dict], lead: float = 120.0, min_dwell: float = 20.0) -> tuple[list[float], list[float], float]:
    """Return (centres, offsets, total_degrees)."""
    centers: list[float] = []
    offsets: list[float] = []
    if not transitions:
        return [], [0.0], 360.0
    c = lead
    centers.append(c)
    offsets.append(transitions[0]["yaw_a"] - c)
    for i in range(1, len(transitions)):
        prev, cur = transitions[i - 1], transitions[i]
        r = (cur["yaw_a"] - prev["yaw_b"]) % 360.0
        need = (prev["width"] + cur["width"]) / 2.0 + min_dwell
        while r < need:
            r += 360.0
        offsets.append(prev["yaw_b"] - c)
        c += r
        centers.append(c)
    offsets.append(transitions[-1]["yaw_b"] - c)
    return centers, offsets, c + lead


def build_journey(store: Store, g: Graph, pl: Plan, width: float = 60.0, lead: float = 120.0,
                  request: dict | None = None, with_flow: bool = True) -> dict:
    yaws = g.yaws
    transitions = []
    for i in range(len(pl.stops) - 1):
        a, _, exit_view = pl.stops[i]
        b, entry_view, _ = pl.stops[i + 1]
        t = estimate_transition(store, a, float(yaws[exit_view]), b, float(yaws[entry_view]), width,
                                with_flow=with_flow)
        e = pl.edge_ids[i]
        t["graph"] = {
            "sim": float(g.sim[e]),
            "sim_rank": float(g.sim_rank[e]),
            "struct": float(g.struct[e]),
            "layout": float(g.layout[e]),
            "color": float(g.color[e]),
            "quality": float(g.quality[e]),
        }
        transitions.append(t)
    return assemble(store, [s[0] for s in pl.stops], transitions, lead=lead, request=request,
                    extra={"model": g.model, "plan_cost": pl.cost})


def assemble(store: Store, panos: list[str], transitions: list[dict], lead: float = 120.0,
             request: dict | None = None, extra: dict | None = None) -> dict:
    centers, offsets, total = layout(transitions, lead)
    for t, c in zip(transitions, centers):
        t["center"] = round(c, 3)
    segments = []
    for i, pid in enumerate(panos):
        seg = pano_meta(store, pid)
        seg["offset"] = round(offsets[i], 3)
        seg["start"] = centers[i - 1] if i > 0 else None
        seg["end"] = centers[i] if i < len(centers) else None
        segments.append(seg)
    km = 0.0
    for s0, s1 in zip(segments, segments[1:]):
        if None not in (s0["lat"], s0["lon"], s1["lat"], s1["lon"]):
            from .geometry import haversine_m

            km += float(haversine_m(s0["lat"], s0["lon"], s1["lat"], s1["lon"])) / 1000
    q = [t["scores"]["quality"] for t in transitions]
    return {
        "id": uuid.uuid4().hex[:12],
        "created": time.time(),
        "request": request or {},
        "total_degrees": round(total, 2),
        "segments": segments,
        "transitions": transitions,
        "stats": {
            "n_panos": len(segments),
            "n_transitions": len(transitions),
            "km_travelled": round(km, 1),
            "mean_quality": round(float(np.mean(q)), 4) if q else None,
            "min_quality": round(float(np.min(q)), 4) if q else None,
            **(extra or {}),
        },
    }


def pair_journey(store: Store, a: str, yaw_a: float, b: str, yaw_b: float, width: float = 60.0,
                 lead: float = 150.0) -> dict:
    """Two-panorama journey for previews and the comparison study."""
    t = estimate_transition(store, a, yaw_a, b, yaw_b, width)
    return assemble(store, [a, b], [t], lead=lead, request={"kind": "pair"})
