"""Panorama manifest (``data/manifest.jsonl``) and image normalisation."""

from __future__ import annotations

import io
import json
import threading
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

from . import config


@dataclass
class Pano:
    id: str
    source: str
    source_id: str
    lat: float | None = None
    lon: float | None = None
    city: str | None = None
    country: str | None = None
    captured_at: str | None = None
    heading: float | None = None  # compass bearing of the image centre (yaw 0)
    camera: str | None = None
    creator: str | None = None
    license: str | None = None
    sequence: str | None = None
    orig_width: int | None = None
    orig_height: int | None = None
    level: list[float] | None = None  # 3x3 levelling rotation, row-major
    extra: dict = field(default_factory=dict)

    @property
    def image_path(self) -> Path:
        return config.PANO_DIR / f"{self.id}.jpg"

    @property
    def thumb_path(self) -> Path:
        return config.THUMB_DIR / f"{self.id}.jpg"

    def to_json(self) -> dict:
        return asdict(self)

    @classmethod
    def from_json(cls, d: dict) -> "Pano":
        known = {k: d[k] for k in cls.__dataclass_fields__ if k in d}
        return cls(**known)


class Store:
    """In-memory view of the manifest with append/rewrite helpers.

    Records are kept in insertion order; the order defines node indices in
    embedding files, so it is never shuffled.
    """

    def __init__(self, path: Path | None = None):
        self.path = path or config.MANIFEST
        self._lock = threading.Lock()
        self.panos: dict[str, Pano] = {}
        self.reload()

    def reload(self) -> None:
        self.panos = {}
        if self.path.exists():
            for line in self.path.read_text().splitlines():
                line = line.strip()
                if line:
                    p = Pano.from_json(json.loads(line))
                    self.panos[p.id] = p

    def __len__(self) -> int:
        return len(self.panos)

    def __contains__(self, pid: str) -> bool:
        return pid in self.panos

    def __getitem__(self, pid: str) -> Pano:
        return self.panos[pid]

    def ids(self) -> list[str]:
        return list(self.panos.keys())

    def all(self) -> list[Pano]:
        return list(self.panos.values())

    def has_source_id(self, source: str, source_id: str) -> bool:
        return any(p.source == source and p.source_id == source_id for p in self.panos.values())

    def add(self, pano: Pano) -> None:
        """Append one record (images must already be written)."""
        with self._lock:
            self.panos[pano.id] = pano
            config.ensure_dirs()
            with self.path.open("a") as f:
                f.write(json.dumps(pano.to_json()) + "\n")

    def save(self) -> None:
        """Rewrite the whole manifest (after edits such as levelling)."""
        with self._lock:
            tmp = self.path.with_suffix(".tmp")
            with tmp.open("w") as f:
                for p in self.panos.values():
                    f.write(json.dumps(p.to_json()) + "\n")
            tmp.replace(self.path)

    def remove(self, pid: str) -> None:
        with self._lock:
            p = self.panos.pop(pid, None)
        if p:
            p.image_path.unlink(missing_ok=True)
            p.thumb_path.unlink(missing_ok=True)
            self.save()

    def cities(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for p in self.panos.values():
            key = p.city or "unknown"
            out[key] = out.get(key, 0) + 1
        return dict(sorted(out.items(), key=lambda kv: -kv[1]))


# ---------------------------------------------------------------------------
# Image handling
# ---------------------------------------------------------------------------


def decode_image(data: bytes) -> np.ndarray:
    """Bytes -> RGB uint8 array, honouring EXIF orientation."""
    img = Image.open(io.BytesIO(data))
    img = ImageOps.exif_transpose(img)
    return np.asarray(img.convert("RGB"))


def normalize_equirect(rgb: np.ndarray, min_aspect: float = 1.9) -> np.ndarray | None:
    """Resize an equirectangular image to the canonical 2048x1024.

    Images wider than 2:1 (cameras that crop the poles) are padded vertically
    around the horizon. Returns None if the image is not a full 360 pano.
    """
    h, w = rgb.shape[:2]
    aspect = w / h
    if aspect < min_aspect:
        return None
    if aspect > 2.02:
        full_h = w // 2
        pad = full_h - h
        top = pad // 2
        rgb = cv2.copyMakeBorder(rgb, top, pad - top, 0, 0, cv2.BORDER_REPLICATE)
    interp = cv2.INTER_AREA if rgb.shape[1] > config.PANO_W else cv2.INTER_CUBIC
    return cv2.resize(rgb, (config.PANO_W, config.PANO_H), interpolation=interp)


def write_pano_images(pid: str, rgb: np.ndarray) -> None:
    """Write the canonical pano and its thumbnail."""
    config.ensure_dirs()
    Image.fromarray(rgb).save(config.PANO_DIR / f"{pid}.jpg", quality=config.JPEG_QUALITY)
    thumb = cv2.resize(rgb, (config.THUMB_W, config.THUMB_H), interpolation=cv2.INTER_AREA)
    Image.fromarray(thumb).save(config.THUMB_DIR / f"{pid}.jpg", quality=85)


_IMG_CACHE: dict[str, np.ndarray] = {}
_IMG_ORDER: list[str] = []
_IMG_LOCK = threading.Lock()


def load_pano(pid: str, cache_size: int = 48) -> np.ndarray:
    """Load a canonical pano as RGB uint8 with a small LRU cache."""
    with _IMG_LOCK:
        if pid in _IMG_CACHE:
            _IMG_ORDER.remove(pid)
            _IMG_ORDER.append(pid)
            return _IMG_CACHE[pid]
    arr = np.asarray(Image.open(config.PANO_DIR / f"{pid}.jpg").convert("RGB"))
    with _IMG_LOCK:
        _IMG_CACHE[pid] = arr
        _IMG_ORDER.append(pid)
        while len(_IMG_ORDER) > cache_size:
            _IMG_CACHE.pop(_IMG_ORDER.pop(0), None)
    return arr
