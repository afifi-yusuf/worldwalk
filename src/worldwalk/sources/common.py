"""Shared helpers for panorama sources: HTTP, diverse sampling, ingest."""

from __future__ import annotations

import hashlib
import random
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field

import httpx
import numpy as np
from tqdm import tqdm

from .. import config
from ..geometry import haversine_m
from ..store import Pano, Store, decode_image, normalize_equirect, write_pano_images


@dataclass
class Candidate:
    """A panorama found by a source search, not yet downloaded."""

    source: str
    source_id: str
    lat: float | None
    lon: float | None
    image_url: str | None = None
    sequence: str | None = None
    captured_at: str | None = None
    heading: float | None = None
    camera: str | None = None
    creator: str | None = None
    license: str | None = None
    extra: dict = field(default_factory=dict)

    @property
    def pano_id(self) -> str:
        prefix = {"mapillary": "mly", "panoramax": "px", "streetview": "gsv", "local": "loc", "synthetic": "syn"}
        short = self.source_id if len(self.source_id) <= 20 else hashlib.sha1(self.source_id.encode()).hexdigest()[:16]
        short = "".join(c if c.isalnum() or c in "-_" else "_" for c in short)
        return f"{prefix.get(self.source, self.source)}_{short}"


def http_client(timeout: float = 60.0) -> httpx.Client:
    return httpx.Client(
        timeout=timeout,
        headers={"User-Agent": config.USER_AGENT},
        follow_redirects=True,
        limits=httpx.Limits(max_connections=16, max_keepalive_connections=8),
    )


def get_with_retry(client: httpx.Client, url: str, params=None, headers=None, tries: int = 4) -> httpx.Response:
    delay = 1.0
    last: Exception | None = None
    for _ in range(tries):
        try:
            r = client.get(url, params=params, headers=headers)
            if r.status_code in (429, 500, 502, 503, 504):
                last = httpx.HTTPStatusError(f"HTTP {r.status_code}", request=r.request, response=r)
                time.sleep(delay)
                delay *= 2
                continue
            return r
        except (httpx.TransportError, httpx.TimeoutException) as e:
            last = e
            time.sleep(delay)
            delay *= 2
    assert last is not None
    raise last


def select_diverse(
    cands: list[Candidate],
    max_n: int,
    min_spacing_m: float = 120.0,
    per_sequence: int = 4,
    seed: int = 0,
) -> list[Candidate]:
    """Greedy spatially-spread subset.

    Consecutive frames of one capture sequence are a few metres apart and
    nearly identical; they would dominate nearest-neighbour search and make
    journeys crawl down a single street. We shuffle, then accept a candidate
    only if it is ``min_spacing_m`` from everything accepted and its sequence
    is under quota. The spacing halves until ``max_n`` is reached or nothing
    is left.
    """
    rng = random.Random(seed)
    pool = [c for c in cands if c.lat is not None and c.lon is not None]
    rng.shuffle(pool)
    chosen: list[Candidate] = []
    seq_count: dict[str, int] = {}
    spacing = min_spacing_m
    used = set()
    while len(chosen) < max_n and spacing >= 5.0:
        lat_arr = np.array([c.lat for c in chosen]) if chosen else np.zeros(0)
        lon_arr = np.array([c.lon for c in chosen]) if chosen else np.zeros(0)
        for i, c in enumerate(pool):
            if len(chosen) >= max_n:
                break
            if i in used:
                continue
            if c.sequence and seq_count.get(c.sequence, 0) >= per_sequence:
                continue
            if len(lat_arr):
                if haversine_m(c.lat, c.lon, lat_arr, lon_arr).min() < spacing:
                    continue
            chosen.append(c)
            used.add(i)
            if c.sequence:
                seq_count[c.sequence] = seq_count.get(c.sequence, 0) + 1
            lat_arr = np.append(lat_arr, c.lat)
            lon_arr = np.append(lon_arr, c.lon)
        spacing /= 2.0
        per_sequence *= 2
    return chosen


def ingest(
    store: Store,
    cands: list[Candidate],
    city: str | None,
    country: str | None,
    workers: int = 8,
    fetch_bytes=None,
) -> list[Pano]:
    """Download candidates, normalise to 2048x1024, write images + manifest.

    ``fetch_bytes(client, cand) -> bytes`` can override the default GET of
    ``cand.image_url`` (Street View stitches several requests).
    """
    todo = [c for c in cands if c.pano_id not in store]
    if not todo:
        return []
    added: list[Pano] = []
    skipped = 0

    def work(c: Candidate):
        with http_client() as client:
            if fetch_bytes is not None:
                data = fetch_bytes(client, c)
            else:
                r = get_with_retry(client, c.image_url)
                r.raise_for_status()
                data = r.content
        rgb = data if isinstance(data, np.ndarray) else decode_image(data)
        h, w = rgb.shape[:2]
        norm = normalize_equirect(rgb)
        if norm is None:
            return None
        write_pano_images(c.pano_id, norm)
        return Pano(
            id=c.pano_id,
            source=c.source,
            source_id=c.source_id,
            lat=c.lat,
            lon=c.lon,
            city=city,
            country=country,
            captured_at=c.captured_at,
            heading=c.heading,
            camera=c.camera,
            creator=c.creator,
            license=c.license,
            sequence=c.sequence,
            orig_width=w,
            orig_height=h,
            extra=c.extra,
        )

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(work, c): c for c in todo}
        for fut in tqdm(as_completed(futs), total=len(futs), desc=f"download {city or ''}".strip()):
            c = futs[fut]
            try:
                p = fut.result()
            except Exception as e:  # keep going; one bad image shouldn't stop a batch
                tqdm.write(f"  ! {c.source_id}: {e}")
                skipped += 1
                continue
            if p is None:
                skipped += 1
                continue
            store.add(p)
            added.append(p)
    if skipped:
        print(f"  skipped {skipped} images (not full 360 or download failed)")
    return added
