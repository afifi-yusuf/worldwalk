"""Paths and global defaults.

Everything on disk lives under ``DATA_DIR`` (``./data`` by default, override with
the ``WORLDWALK_DATA`` environment variable)::

    data/
      manifest.jsonl          one JSON record per panorama
      panos/<id>.jpg          canonical 2048x1024 equirectangular image
      thumbs/<id>.jpg         512x256 preview
      embeddings/<model>.npz  per-view embeddings for one model
      descriptors.npz         cheap pixel descriptors used to rerank candidates
      graphs/<model>.npz      transition graph built from one embedding model
      cache/transitions/      estimated transition parameters (JSON)
      ratings.jsonl           user ratings of transitions (journey page)
      study.jsonl             2AFC blind comparisons (study page)
"""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
WEB_DIR = REPO_ROOT / "web"


def _load_dotenv() -> None:
    """Minimal .env loader so API tokens can live in ``worldwalk/.env``."""
    env_file = REPO_ROOT / ".env"
    if not env_file.exists():
        return
    for line in env_file.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


_load_dotenv()

DATA_DIR = Path(os.environ.get("WORLDWALK_DATA", REPO_ROOT / "data")).resolve()
PANO_DIR = DATA_DIR / "panos"
THUMB_DIR = DATA_DIR / "thumbs"
EMBED_DIR = DATA_DIR / "embeddings"
GRAPH_DIR = DATA_DIR / "graphs"
CACHE_DIR = DATA_DIR / "cache"
MANIFEST = DATA_DIR / "manifest.jsonl"
DESCRIPTORS = DATA_DIR / "descriptors.npz"
RATINGS = DATA_DIR / "ratings.jsonl"
STUDY = DATA_DIR / "study.jsonl"

# Canonical panorama size. The viewer stores panos in a WebGL texture array,
# which needs every layer to have identical dimensions.
PANO_W, PANO_H = 2048, 1024
THUMB_W, THUMB_H = 512, 256
JPEG_QUALITY = 90

# Each panorama is split into N_VIEWS perspective views around the horizon.
# Graph nodes are (panorama, view) pairs, so this also sets the yaw resolution
# of transitions before refinement.
N_VIEWS = 8
VIEW_FOV = 90.0
VIEW_SIZE = 224

MAPILLARY_TOKEN_ENV = "MAPILLARY_ACCESS_TOKEN"
GOOGLE_KEY_ENV = "GOOGLE_MAPS_API_KEY"

USER_AGENT = "worldwalk-research/0.1 (CS280A student project)"


def ensure_dirs() -> None:
    for d in (DATA_DIR, PANO_DIR, THUMB_DIR, EMBED_DIR, GRAPH_DIR, CACHE_DIR / "transitions"):
        d.mkdir(parents=True, exist_ok=True)
