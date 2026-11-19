"""Panoramax (https://panoramax.fr) — open, federated street-level imagery.

No API key is needed. Coverage is densest in France but there are 360°
captures in many other places (Brussels, San Francisco, Tokyo, ...). The
meta-catalogue at api.panoramax.xyz aggregates all public instances and
serves a STAC API.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

from tqdm import tqdm

from ..cities import grid_cells
from .common import Candidate, get_with_retry, http_client

API = "https://api.panoramax.xyz/api"


def _is_360(props: dict) -> bool:
    io = props.get("pers:interior_orientation") or {}
    if io.get("field_of_view") == 360:
        return True
    exif = props.get("exif") or {}
    return str(exif.get("Xmp.GPano.ProjectionType", "")).lower() == "equirectangular"


def _to_candidate(f: dict) -> Candidate | None:
    props = f.get("properties", {})
    if not _is_360(props):
        return None
    assets = f.get("assets", {})
    url = (assets.get("sd") or assets.get("hd") or {}).get("href")
    if not url:
        return None
    lon, lat = f["geometry"]["coordinates"][:2]
    io = props.get("pers:interior_orientation") or {}
    providers = f.get("providers") or []
    creator = providers[-1].get("name") if providers else None
    return Candidate(
        source="panoramax",
        source_id=f["id"],
        lat=float(lat),
        lon=float(lon),
        image_url=url,
        sequence=f.get("collection"),
        captured_at=props.get("datetime"),
        heading=props.get("view:azimuth"),
        camera=" ".join(x for x in (io.get("camera_manufacturer"), io.get("camera_model")) if x) or None,
        creator=creator,
        license=props.get("license"),
        extra={"hd_url": (assets.get("hd") or {}).get("href")},
    )


def search(bbox, cell_deg: float = 0.008, per_cell: int = 60, workers: int = 6) -> list[Candidate]:
    """Query a grid over ``bbox`` so results are spread across the area.

    A single bbox query returns frames clustered in a handful of sequences,
    so we ask many small cells for a few results each instead.
    """
    cells = grid_cells(bbox, cell_deg)

    def query(cell):
        with http_client() as client:
            r = get_with_retry(
                client,
                f"{API}/search",
                params={"bbox": ",".join(f"{x:.6f}" for x in cell), "limit": per_cell},
            )
            if r.status_code != 200:
                return []
            return [c for f in r.json().get("features", []) if (c := _to_candidate(f))]

    out: dict[str, Candidate] = {}
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for res in tqdm(ex.map(query, cells), total=len(cells), desc="panoramax search"):
            for c in res:
                out[c.source_id] = c
    return list(out.values())
