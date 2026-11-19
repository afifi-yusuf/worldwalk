"""Cheap per-view pixel descriptors used to rerank embedding neighbours.

Embedding similarity says two views show the same *kind* of scene; it says
little about whether they will blend without ghosting. These tiny
descriptors capture what matters for blending at negligible cost:

* ``tiny``   – 32x24 Lab patch of the transition region (structure + colour)
* ``layout`` – per-row profiles of brightness and horizontal / vertical edge
               energy over pitch -60..60 (horizon height, sky/facade/road split)

``data/descriptors.npz`` holds (N, V, ...) arrays keyed by ``pano_ids``.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from tqdm import tqdm

from . import config
from .embed.pipeline import view_yaws
from .geometry import equirect_patch, level_matrix
from .store import Store, load_pano

TINY_W, TINY_H = 32, 24
TINY_HALF_YAW = 36.0
TINY_PITCH = 27.0
LAYOUT_ROWS = 24
LAYOUT_PITCH = 60.0


def describe_pano(pano: np.ndarray, level=None, n_views: int = config.N_VIEWS) -> tuple[np.ndarray, np.ndarray]:
    lv = level_matrix(level)
    small = cv2.resize(pano, (512, 256), interpolation=cv2.INTER_AREA)
    tiny = np.zeros((n_views, TINY_H, TINY_W, 3), np.float32)
    layout = np.zeros((n_views, LAYOUT_ROWS, 3), np.float32)
    for k, yaw in enumerate(view_yaws(n_views)):
        patch = equirect_patch(small, yaw, TINY_HALF_YAW, -TINY_PITCH, TINY_PITCH, 1.5, lv)
        patch = cv2.resize(patch, (TINY_W, TINY_H), interpolation=cv2.INTER_AREA)
        tiny[k] = cv2.cvtColor(patch.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)
        big = equirect_patch(small, yaw, TINY_HALF_YAW, -LAYOUT_PITCH, LAYOUT_PITCH, 1.0, lv)
        lum = cv2.cvtColor(big, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
        gy = np.abs(cv2.Sobel(lum, cv2.CV_32F, 0, 1, ksize=3))
        gx = np.abs(cv2.Sobel(lum, cv2.CV_32F, 1, 0, ksize=3))
        rows = lambda a: cv2.resize(a.mean(axis=1, keepdims=True), (1, LAYOUT_ROWS), interpolation=cv2.INTER_AREA)[:, 0]
        layout[k] = np.stack([rows(lum), rows(gy) * 4, rows(gx) * 4], axis=-1)
    return tiny, layout


def compute_descriptors(store: Store, n_views: int = config.N_VIEWS, force: bool = False) -> dict:
    existing = None if force else load_descriptors()
    have = set(existing["pano_ids"]) if existing else set()
    todo = [p for p in store.all() if p.id not in have and p.image_path.exists()]
    if not todo:
        print(f"[descriptors] up to date ({len(have)} panos)")
        return existing  # type: ignore[return-value]

    def work(p):
        return describe_pano(load_pano(p.id, cache_size=8), p.level, n_views)

    tinys, layouts = [], []
    with ThreadPoolExecutor(max_workers=6) as ex:
        for tiny, layout in tqdm(ex.map(work, todo), total=len(todo), desc="descriptors"):
            tinys.append(tiny)
            layouts.append(layout)
    ids = [p.id for p in todo]
    tiny = np.stack(tinys)
    layout = np.stack(layouts)
    if existing:
        ids = list(existing["pano_ids"]) + ids
        tiny = np.concatenate([existing["tiny"], tiny])
        layout = np.concatenate([existing["layout"], layout])
    np.savez(config.DESCRIPTORS, pano_ids=np.array(ids), tiny=tiny.astype(np.float16), layout=layout.astype(np.float16))
    return load_descriptors()  # type: ignore[return-value]


def load_descriptors() -> dict | None:
    if not config.DESCRIPTORS.exists():
        return None
    z = np.load(config.DESCRIPTORS, allow_pickle=False)
    return {
        "pano_ids": [str(x) for x in z["pano_ids"]],
        "tiny": z["tiny"].astype(np.float32),
        "layout": z["layout"].astype(np.float32),
    }


def pair_scores(tiny_a: np.ndarray, tiny_b: np.ndarray, lay_a: np.ndarray, lay_b: np.ndarray) -> dict[str, np.ndarray]:
    """Vectorised compatibility of view pairs (arrays with a leading pair axis).

    Returns, per pair:
      struct  NCC of mean-removed Lab patches (-1..1), mostly luminance structure
      color   distance between mean Lab colours (Delta E units)
      layout  mean correlation of the three row profiles (-1..1)
    """
    def ncc(a, b, axes):
        a = a - a.mean(axis=axes, keepdims=True)
        b = b - b.mean(axis=axes, keepdims=True)
        num = (a * b).sum(axis=axes)
        den = np.sqrt((a * a).sum(axis=axes) * (b * b).sum(axis=axes)) + 1e-6
        return num / den

    w = np.array([1.0, 0.35, 0.35], np.float32)  # weight L over a/b for structure
    struct = ncc(tiny_a * w, tiny_b * w, (1, 2, 3))
    color = np.linalg.norm(tiny_a.mean(axis=(1, 2)) - tiny_b.mean(axis=(1, 2)), axis=-1)
    layout = ncc(lay_a, lay_b, (1,)).mean(axis=-1)
    return {"struct": struct, "color": color, "layout": layout}
