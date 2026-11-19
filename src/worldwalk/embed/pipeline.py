"""Embed every panorama's views with one model, incrementally.

Output: ``data/embeddings/<model>.npz`` with
  pano_ids  (N,)            panorama ids, in manifest order at embed time
  emb       (N, V, D) f16   L2-normalised view embeddings
  yaws      (V,)            view yaw angles (degrees)
  fov, size                 view rendering parameters
"""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from tqdm import tqdm

from .. import config
from ..geometry import level_matrix, render_perspective
from ..store import Store, load_pano
from . import get_embedder, l2n


def view_yaws(n_views: int = config.N_VIEWS) -> np.ndarray:
    return np.arange(n_views, dtype=np.float64) * 360.0 / n_views


def render_views(pano: np.ndarray, level=None, n_views=config.N_VIEWS, fov=config.VIEW_FOV, size=config.VIEW_SIZE):
    lv = level_matrix(level)
    return [render_perspective(pano, float(y), 0.0, fov, size, size, lv) for y in view_yaws(n_views)]


@dataclass
class EmbeddingSet:
    model: str
    pano_ids: list[str]
    emb: np.ndarray  # (N, V, D) float32
    yaws: np.ndarray
    fov: float

    @property
    def n_views(self) -> int:
        return self.emb.shape[1]

    @property
    def dim(self) -> int:
        return self.emb.shape[2]

    def index(self) -> dict[str, int]:
        return {pid: i for i, pid in enumerate(self.pano_ids)}

    def flat(self) -> np.ndarray:
        return self.emb.reshape(-1, self.dim)


def emb_path(model: str) -> Path:
    return config.EMBED_DIR / f"{model}.npz"


def load_embeddings(model: str) -> EmbeddingSet | None:
    p = emb_path(model)
    if not p.exists():
        return None
    z = np.load(p, allow_pickle=False)
    return EmbeddingSet(
        model=model,
        pano_ids=[str(x) for x in z["pano_ids"]],
        emb=z["emb"].astype(np.float32),
        yaws=z["yaws"],
        fov=float(z["fov"]),
    )


def available_models() -> list[str]:
    if not config.EMBED_DIR.exists():
        return []
    return sorted(p.stem for p in config.EMBED_DIR.glob("*.npz"))


def embed_dataset(model: str, store: Store, n_views: int = config.N_VIEWS, fov: float = config.VIEW_FOV,
                  size: int = config.VIEW_SIZE, force: bool = False, chunk_panos: int = 16) -> EmbeddingSet:
    config.ensure_dirs()
    existing = None if force else load_embeddings(model)
    if existing is not None and (existing.n_views != n_views or abs(existing.fov - fov) > 1e-6):
        print(f"[{model}] view settings changed; recomputing from scratch")
        existing = None
    have = set(existing.pano_ids) if existing else set()
    todo = [p for p in store.all() if p.id not in have and p.image_path.exists()]
    if not todo:
        print(f"[{model}] up to date ({len(have)} panos)")
        return existing  # type: ignore[return-value]

    embedder = get_embedder(model)
    t0 = time.time()
    new_ids: list[str] = []
    new_emb: list[np.ndarray] = []

    def views_for(p):
        return render_views(load_pano(p.id, cache_size=8), p.level, n_views, fov, size)

    with ThreadPoolExecutor(max_workers=4) as ex:
        chunks = [todo[i : i + chunk_panos] for i in range(0, len(todo), chunk_panos)]
        bar = tqdm(total=len(todo), desc=f"embed {model}")
        for chunk in chunks:
            views = list(ex.map(views_for, chunk))
            flat = [v for vs in views for v in vs]
            out = []
            bs = embedder.batch_size
            for i in range(0, len(flat), bs):
                out.append(embedder.embed_images(flat[i : i + bs]))
            e = l2n(np.concatenate(out)).reshape(len(chunk), n_views, -1)
            new_emb.append(e)
            new_ids.extend(p.id for p in chunk)
            bar.update(len(chunk))
        bar.close()

    emb = np.concatenate(new_emb)
    ids = new_ids
    if existing is not None:
        emb = np.concatenate([existing.emb, emb])
        ids = existing.pano_ids + new_ids
    np.savez(
        emb_path(model),
        pano_ids=np.array(ids),
        emb=emb.astype(np.float16),
        yaws=view_yaws(n_views),
        fov=np.float64(fov),
        size=np.int64(size),
    )
    dt = time.time() - t0
    print(f"[{model}] embedded {len(todo)} panos x {n_views} views in {dt:.0f}s -> {emb_path(model)}")
    return load_embeddings(model)  # type: ignore[return-value]
