"""Mapillary API v4 — the main large-scale source.

Requires a free client access token (``MLY|...``) from
https://www.mapillary.com/dashboard/developers, provided via the
``MAPILLARY_ACCESS_TOKEN`` environment variable or ``worldwalk/.env``.

The image search endpoint caps the number of results per request and rejects
very large bounding boxes, so we search a quadtree: each cell that comes back
saturated (or errors) is split in four and searched again.
"""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

import httpx
from tqdm import tqdm

from .. import config
from ..cities import grid_cells
from .common import Candidate, get_with_retry, http_client

API = "https://graph.mapillary.com/images"
FIELDS = ",".join(
    [
        "id",
        "geometry",
        "computed_geometry",
        "compass_angle",
        "computed_compass_angle",
        "captured_at",
        "camera_type",
        "is_pano",
        "sequence",
        "creator",
        "make",
        "model",
        "width",
        "height",
        "thumb_2048_url",
    ]
)
PANO_CAMERA_TYPES = {"spherical", "equirectangular"}


def token() -> str:
    tok = os.environ.get(config.MAPILLARY_TOKEN_ENV, "").strip()
    if not tok:
        raise SystemExit(
            f"Mapillary needs an access token. Create an app at "
            f"https://www.mapillary.com/dashboard/developers and put\n"
            f"  {config.MAPILLARY_TOKEN_ENV}=MLY|...\n"
            f"in worldwalk/.env (or export it)."
        )
    return tok


def _to_candidate(d: dict) -> Candidate | None:
    if not d.get("is_pano") and d.get("camera_type") not in PANO_CAMERA_TYPES:
        return None
    geom = d.get("computed_geometry") or d.get("geometry")
    url = d.get("thumb_2048_url")
    if not geom or not url:
        return None
    lon, lat = geom["coordinates"][:2]
    captured = d.get("captured_at")
    if isinstance(captured, (int, float)):
        captured = datetime.fromtimestamp(captured / 1000, tz=timezone.utc).isoformat()
    heading = d.get("computed_compass_angle", d.get("compass_angle"))
    creator = (d.get("creator") or {}).get("username") if isinstance(d.get("creator"), dict) else None
    seq = d.get("sequence")
    if isinstance(seq, dict):
        seq = seq.get("id")
    return Candidate(
        source="mapillary",
        source_id=str(d["id"]),
        lat=float(lat),
        lon=float(lon),
        image_url=url,
        sequence=seq,
        captured_at=captured,
        heading=float(heading) if heading is not None else None,
        camera=" ".join(x for x in (d.get("make"), d.get("model")) if x) or None,
        creator=creator,
        license="CC-BY-SA 4.0",
        extra={"camera_type": d.get("camera_type"), "width": d.get("width"), "height": d.get("height")},
    )


def _search_cell(client, tok: str, cell, limit: int, depth: int, max_depth: int, out: dict) -> None:
    params = {
        "access_token": tok,
        "fields": FIELDS,
        "bbox": ",".join(f"{x:.6f}" for x in cell),
        "is_pano": "true",
        "limit": limit,
    }
    try:
        r = get_with_retry(client, API, params=params)
    except httpx.HTTPStatusError:
        # Mapillary answers 5xx when a cell holds too much data: split it like a saturated one.
        r = None
    if r is not None and r.status_code in (401, 403):
        raise SystemExit(f"Mapillary rejected the token (HTTP {r.status_code}): {r.text[:200]}")
    data = r.json().get("data", []) if r is not None and r.status_code == 200 else None
    saturated = data is None or len(data) >= limit
    if data:
        for d in data:
            c = _to_candidate(d)
            if c:
                out[c.source_id] = c
    if saturated and depth < max_depth:
        x0, y0, x1, y1 = cell
        xm, ym = (x0 + x1) / 2, (y0 + y1) / 2
        for sub in ((x0, y0, xm, ym), (xm, y0, x1, ym), (x0, ym, xm, y1), (xm, ym, x1, y1)):
            _search_cell(client, tok, sub, limit, depth + 1, max_depth, out)


def search(bbox, cell_deg: float = 0.01, limit: int = 500, max_depth: int = 2, workers: int = 8) -> list[Candidate]:
    tok = token()
    cells = grid_cells(bbox, cell_deg)

    def run(cell):
        out: dict[str, Candidate] = {}
        with http_client() as client:
            _search_cell(client, tok, cell, limit, 0, max_depth, out)
        return out

    found: dict[str, Candidate] = {}
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for res in tqdm(ex.map(run, cells), total=len(cells), desc="mapillary search"):
            found.update(res)
    return list(found.values())
