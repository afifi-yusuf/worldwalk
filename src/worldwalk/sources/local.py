"""Import equirectangular images from a local folder (e.g. Mapillary Metropolis).

GPS is read from EXIF when present. Images that are not ~2:1 are skipped.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

from PIL import Image
from tqdm import tqdm

from ..store import Pano, Store, decode_image, normalize_equirect, write_pano_images

EXTS = {".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff"}


def _gps(img: Image.Image) -> tuple[float | None, float | None, float | None]:
    try:
        gps = img.getexif().get_ifd(0x8825)
    except Exception:
        return None, None, None
    if not gps:
        return None, None, None

    def dms(v):
        d, m, s = (float(x) for x in v)
        return d + m / 60 + s / 3600

    try:
        lat = dms(gps[2]) * (-1 if gps.get(1) in ("S", b"S") else 1)
        lon = dms(gps[4]) * (-1 if gps.get(3) in ("W", b"W") else 1)
    except Exception:
        return None, None, None
    heading = float(gps[17]) if 17 in gps else None
    return lat, lon, heading


def import_folder(store: Store, folder: Path, city: str | None, country: str | None, limit: int | None = None,
                  recursive: bool = True) -> list[Pano]:
    files = sorted(p for p in (folder.rglob("*") if recursive else folder.iterdir()) if p.suffix.lower() in EXTS)
    if limit:
        files = files[:limit]
    added = []
    for path in tqdm(files, desc=f"import {folder.name}"):
        pid = "loc_" + hashlib.sha1(str(path.resolve()).encode()).hexdigest()[:16]
        if pid in store:
            continue
        data = path.read_bytes()
        with Image.open(path) as im:
            w, h = im.size
            lat, lon, heading = _gps(im)
        if not 1.9 <= w / h <= 2.6:
            continue
        rgb = normalize_equirect(decode_image(data))
        if rgb is None:
            continue
        write_pano_images(pid, rgb)
        p = Pano(id=pid, source="local", source_id=str(path), lat=lat, lon=lon, city=city, country=country,
                 heading=heading, orig_width=w, orig_height=h, extra={"file": path.name})
        store.add(p)
        added.append(p)
    return added
