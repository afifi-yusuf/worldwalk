"""Horizon levelling from the vertical vanishing point.

Panoramas from different cameras (car rigs, helmets, handheld) are often a
few degrees off level, which makes horizons disagree when two of them are
blended. In a levelled panorama every world-vertical line (building edges,
poles, door frames) lies on a great circle through the zenith. We:

1. render 8 perspective views and detect line segments (LSD);
2. keep near-vertical segments and turn each into the normal of its great
   circle, ``n = r1 x r2`` for endpoint rays r1, r2;
3. find the direction ``v`` most orthogonal to all normals (RANSAC over
   normal pairs, then a weighted SVD refit) — the vertical vanishing point;
4. store the rotation that maps ``v`` to straight up in the manifest
   (``level``). The viewer and every offline step apply it while sampling,
   so the image files themselves are never resampled.

Run this *before* ``worldwalk embed`` (or re-embed with ``--force``).
"""

from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from tqdm import tqdm

from .geometry import render_perspective, rot_y, rotation_between
from .store import Store, load_pano

UP = np.array([0.0, 1.0, 0.0])


def vertical_segment_normals(pano: np.ndarray, n_views: int = 8, fov: float = 90.0, size: int = 512,
                             max_tilt_deg: float = 30.0, min_len: float = 30.0):
    lsd = cv2.createLineSegmentDetector()
    tanh = math.tan(math.radians(fov / 2))
    normals, weights = [], []
    for k in range(n_views):
        yaw = k * 360.0 / n_views
        view = render_perspective(pano, yaw, 0.0, fov, size, size)
        gray = cv2.cvtColor(view, cv2.COLOR_RGB2GRAY)
        lines = lsd.detect(gray)[0]
        if lines is None:
            continue
        lines = lines.reshape(-1, 4)
        dx = lines[:, 2] - lines[:, 0]
        dy = lines[:, 3] - lines[:, 1]
        length = np.hypot(dx, dy)
        tilt = np.degrees(np.arctan2(np.abs(dx), np.abs(dy)))
        keep = (length >= min_len) & (tilt <= max_tilt_deg)
        if not keep.any():
            continue
        l = lines[keep]

        def rays(x, y):
            xn = ((x + 0.5) / size * 2 - 1) * tanh
            yn = (1 - (y + 0.5) / size * 2) * tanh
            r = np.stack([xn, yn, np.ones_like(xn)], -1)
            return r @ rot_y(yaw).T

        n = np.cross(rays(l[:, 0], l[:, 1]), rays(l[:, 2], l[:, 3]))
        n /= np.linalg.norm(n, axis=1, keepdims=True)
        normals.append(n)
        weights.append(length[keep])
    if not normals:
        return np.zeros((0, 3)), np.zeros(0)
    return np.concatenate(normals), np.concatenate(weights)


def estimate_vertical(normals: np.ndarray, weights: np.ndarray, max_angle: float = 12.0, iters: int = 400,
                      inlier_deg: float = 1.5, seed: int = 0):
    """Return (v, n_inliers) or (None, 0)."""
    if len(normals) < 10:
        return None, 0
    rng = np.random.default_rng(seed)
    thr = math.sin(math.radians(inlier_deg))
    cos_max = math.cos(math.radians(max_angle))
    best_v, best_score = None, 0.0
    for _ in range(iters):
        i, j = rng.choice(len(normals), 2, replace=False)
        v = np.cross(normals[i], normals[j])
        nv = np.linalg.norm(v)
        if nv < 1e-6:
            continue
        v /= nv
        if v[1] < 0:
            v = -v
        if v[1] < cos_max:
            continue
        inl = np.abs(normals @ v) < thr
        score = weights[inl].sum()
        if score > best_score:
            best_score, best_v = score, v
    if best_v is None:
        return None, 0
    inl = np.abs(normals @ best_v) < thr
    if inl.sum() < 12:
        return None, int(inl.sum())
    a = normals[inl] * np.sqrt(weights[inl])[:, None]
    v = np.linalg.svd(a)[2][-1]
    if v[1] < 0:
        v = -v
    if v[1] < cos_max:
        return None, int(inl.sum())
    return v, int(inl.sum())


def estimate_level(pano: np.ndarray, max_angle: float = 12.0) -> tuple[np.ndarray | None, dict]:
    normals, weights = vertical_segment_normals(pano)
    v, n_in = estimate_vertical(normals, weights, max_angle)
    info = {"segments": int(len(normals)), "inliers": n_in}
    if v is None:
        return None, info
    info["tilt_deg"] = round(math.degrees(math.acos(min(1.0, float(v[1])))), 3)
    return rotation_between(v, UP), info


def level_dataset(store: Store, force: bool = False, max_angle: float = 12.0) -> None:
    todo = [p for p in store.all() if force or p.level is None]
    if not todo:
        print("all panoramas already levelled")
        return

    def work(p):
        R, info = estimate_level(load_pano(p.id, cache_size=8), max_angle)
        return p, R, info

    tilts = []
    n_ok = 0
    with ThreadPoolExecutor(max_workers=4) as ex:
        for p, R, info in tqdm(ex.map(work, todo), total=len(todo), desc="level"):
            if R is None:
                p.level = np.eye(3).reshape(-1).tolist()  # mark as processed
            else:
                p.level = np.round(R, 6).reshape(-1).tolist()
                tilts.append(info["tilt_deg"])
                n_ok += 1
            p.extra["level_info"] = info
    store.save()
    if tilts:
        print(f"levelled {n_ok}/{len(todo)} panoramas; median tilt {np.median(tilts):.2f}°, max {np.max(tilts):.2f}°")
    else:
        print("no confident vertical estimates (not enough vertical structure)")
    print("re-run `worldwalk embed --force` so views use the levelled panoramas")
