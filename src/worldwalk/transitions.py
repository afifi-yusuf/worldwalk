"""Estimate how to blend view ``(A, yaw_a)`` into view ``(B, yaw_b)``.

All quantities live in *local transition coordinates* q = (x, y) in degrees:
x is yaw relative to the transition centre, y is pitch. ``A(x, y)`` means
pano A sampled at (yaw_a + x, y), likewise for B.

Estimated parameters (consumed by the WebGL shader and ``render.py``):

* **align** — a similarity ``M q = s * q + (0, dpitch)`` with ``B(q) ≈ A(M q)``,
  found by template matching over scale and translation. Any yaw offset is
  folded into ``yaw_a`` so the centres correspond.
* **color** — mean / std per channel (linear RGB) of both sides over the
  blend window; the renderer pulls both towards their midpoint.
* **seam** — a minimum-cost vertical path through ``|A - B|`` (dynamic
  programming, as in image quilting), stored as yaw offset vs pitch.
* **flow** — optional dense residual warp (DIS optical flow, smoothed) with
  ``B(q) ≈ A(q + F(q))``, for morph-style transitions.
* **scores** — similarity diagnostics used in evaluation.
"""

from __future__ import annotations

import base64
import hashlib
import json
import math

import cv2
import numpy as np

from . import config
from .geometry import level_matrix, local_grid, sample_equirect, wrap360
from .store import Store, load_pano

PX_PER_DEG = 2.0
SEAM_SAMPLES = 33
SEAM_PITCH = (-60.0, 60.0)
SCALES = (0.8, 0.85, 0.9, 0.95, 1.0, 1.05, 1.1, 1.15, 1.2, 1.25)
FLOW_W, FLOW_H = 48, 32


def srgb_to_linear(x):
    x = np.asarray(x, dtype=np.float32) / 255.0
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def _patch(pano, level, yaw_c, x_half, y_lo, y_hi, ppd=PX_PER_DEG, scale=1.0, dpitch=0.0):
    """Sample pano on a local grid; with scale/dpitch the grid is mapped by M."""
    gx, gy = local_grid(0.0, x_half, y_lo, y_hi, ppd)
    return sample_equirect(pano, yaw_c + gx * scale, np.clip(gy * scale + dpitch, -90, 90), level)


def _structure(img: np.ndarray) -> np.ndarray:
    """Illumination-robust grey image: local contrast normalisation."""
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    g = cv2.GaussianBlur(g, (0, 0), 1.0)
    mu = cv2.GaussianBlur(g, (0, 0), 8)
    sd = np.sqrt(np.maximum(cv2.GaussianBlur((g - mu) ** 2, (0, 0), 8), 1e-6))
    return ((g - mu) / (sd + 0.05)).astype(np.float32)


def _ncc(a, b):
    a = a - a.mean()
    b = b - b.mean()
    return float((a * b).sum() / (np.sqrt((a * a).sum() * (b * b).sum()) + 1e-6))


def estimate_alignment(A, la, ya, B, lb, yb, search_x=18.0, search_y=10.0):
    """Return (dyaw, dpitch, scale, ncc_identity, ncc_best)."""
    tx, ty = 30.0, 28.0  # template half-extent (degrees)
    big = _structure(_patch(A, la, ya, tx + search_x, -(ty + search_y), ty + search_y))
    ident_t = _structure(_patch(B, lb, yb, tx, -ty, ty))
    ident_a = _structure(_patch(A, la, ya, tx, -ty, ty))
    ncc_id = _ncc(ident_a, ident_t)
    best = (0.0, 0.0, 1.0, ncc_id)
    for s in SCALES:
        # Template in A's frame: T(r) = B(r / s).
        templ = _structure(_patch(B, lb, yb, tx, -ty, ty, scale=1.0 / s))
        res = cv2.matchTemplate(big, templ, cv2.TM_CCOEFF_NORMED)
        # Penalise large motions a little so ties go to the simplest warp.
        hh, ww = res.shape
        oy = (np.arange(hh) - (hh - 1) / 2) / PX_PER_DEG
        ox = (np.arange(ww) - (ww - 1) / 2) / PX_PER_DEG
        pen = 0.04 * (np.abs(ox)[None, :] / search_x + np.abs(oy)[:, None] / search_y) + 0.15 * abs(math.log(s))
        score = res - pen
        iy, ix = np.unravel_index(int(np.argmax(score)), score.shape)
        if score[iy, ix] > best[3] - 0.0:
            # Image rows go top->bottom (pitch decreasing), so +row = -pitch.
            best = (float(ox[ix]), float(-oy[iy]), s, float(score[iy, ix]))
    dyaw, dpitch, s, sc = best
    # Only accept warps that clearly beat doing nothing.
    if sc - ncc_id < 0.03:
        return 0.0, 0.0, 1.0, ncc_id, ncc_id
    return dyaw, dpitch, s, ncc_id, sc


def _seam(diff: np.ndarray, x_half: float) -> np.ndarray:
    """DP minimum vertical seam through a cost image -> x offset per row (deg)."""
    h, w = diff.shape
    cost = diff.astype(np.float64).copy()
    # Mild preference for the centre so flat regions (sky) don't drift.
    cols = (np.arange(w) - (w - 1) / 2) / ((w - 1) / 2)
    cost += 0.15 * diff.mean() * cols[None, :] ** 2
    acc = cost.copy()
    back = np.zeros((h, w), np.int64)
    for r in range(1, h):
        prev = acc[r - 1]
        left = np.r_[np.inf, prev[:-1]]
        right = np.r_[prev[1:], np.inf]
        stack = np.stack([left, prev, right])
        k = np.argmin(stack, axis=0)
        back[r] = k - 1
        acc[r] += stack[k, np.arange(w)]
    path = np.zeros(h, np.int64)
    path[-1] = int(np.argmin(acc[-1]))
    for r in range(h - 1, 0, -1):
        path[r - 1] = path[r] + back[r, path[r]]
    x = (path + 0.5) / w * 2 * x_half - x_half
    x = cv2.GaussianBlur(x.reshape(-1, 1).astype(np.float32), (1, 0), 3).reshape(-1)
    return x


def _flow(a_img, b_img) -> np.ndarray:
    """Smoothed DIS flow with B(q) ≈ A(q + F(q)); returns degrees (h, w, 2)."""
    ga = cv2.cvtColor(a_img, cv2.COLOR_RGB2GRAY)
    gb = cv2.cvtColor(b_img, cv2.COLOR_RGB2GRAY)
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    f = dis.calc(gb, ga, None)  # gb(x) ≈ ga(x + f(x))
    f = cv2.GaussianBlur(f, (0, 0), 7)
    f /= PX_PER_DEG
    f[..., 1] *= -1  # rows grow downwards; pitch grows upwards
    mag = np.linalg.norm(f, axis=-1, keepdims=True)
    f = f * np.minimum(1.0, 6.0 / np.maximum(mag, 1e-6))
    # Taper to zero at the top/bottom so the warp fades out smoothly.
    h = f.shape[0]
    taper = np.sin(np.linspace(0, np.pi, h)) ** 0.5
    return (f * taper[:, None, None]).astype(np.float32)


def transition_key(a, yaw_a, b, yaw_b, width, level_a=None, level_b=None) -> str:
    lv = lambda m: "id" if m is None else ",".join(f"{x:.4f}" for x in m)
    raw = f"{a}|{yaw_a:.1f}|{b}|{yaw_b:.1f}|{width:.0f}|{lv(level_a)}|{lv(level_b)}|v3"
    return hashlib.sha1(raw.encode()).hexdigest()[:20]


def estimate_transition(store: Store, a: str, yaw_a: float, b: str, yaw_b: float, width: float = 60.0,
                        use_cache: bool = True, with_flow: bool = True) -> dict:
    key = transition_key(a, yaw_a, b, yaw_b, width, store[a].level, store[b].level)
    cache = config.CACHE_DIR / "transitions" / f"{key}.json"
    if use_cache and cache.exists():
        return json.loads(cache.read_text())

    A, B = load_pano(a), load_pano(b)
    la, lb = level_matrix(store[a].level), level_matrix(store[b].level)
    dyaw, dpitch, scale, ncc_id, ncc_al = estimate_alignment(A, la, yaw_a, B, lb, yaw_b)
    ya = float(wrap360(yaw_a + dyaw))

    half = width / 2.0
    # Aligned samples over the blend window: B(q) vs A(M q).
    a_win = _patch(A, la, ya, half, -40, 40, scale=scale, dpitch=dpitch)
    b_win = _patch(B, lb, yaw_b, half, -40, 40)
    la_lin, lb_lin = srgb_to_linear(a_win).reshape(-1, 3), srgb_to_linear(b_win).reshape(-1, 3)
    color = {
        "mu_a": la_lin.mean(0).round(5).tolist(),
        "sd_a": la_lin.std(0).round(5).tolist(),
        "mu_b": lb_lin.mean(0).round(5).tolist(),
        "sd_b": lb_lin.std(0).round(5).tolist(),
    }
    lab_a = cv2.cvtColor(a_win.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
    lab_b = cv2.cvtColor(b_win.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
    color_de = float(np.linalg.norm(lab_a.reshape(-1, 3).mean(0) - lab_b.reshape(-1, 3).mean(0)))

    # Seam over the central 70% of the window, pitch -60..60, after removing
    # the mean colour difference (the colour correction handles that part).
    sx = half * 0.7
    a_s = _patch(A, la, ya, sx, *SEAM_PITCH, ppd=1.0, scale=scale, dpitch=dpitch)
    b_s = _patch(B, lb, yaw_b, sx, *SEAM_PITCH, ppd=1.0)
    la_s = cv2.cvtColor(a_s.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
    lb_s = cv2.cvtColor(b_s.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
    la_s -= la_s.reshape(-1, 3).mean(0)
    lb_s -= lb_s.reshape(-1, 3).mean(0)
    diff = cv2.GaussianBlur(np.linalg.norm(la_s - lb_s, axis=-1), (0, 0), 1.5)
    seam_rows = _seam(diff, sx)
    rows_pitch = np.linspace(SEAM_PITCH[1], SEAM_PITCH[0], len(seam_rows))
    samples_pitch = np.linspace(SEAM_PITCH[0], SEAM_PITCH[1], SEAM_SAMPLES)
    seam = np.interp(samples_pitch, rows_pitch[::-1], seam_rows[::-1])
    path_cols = np.clip(((seam_rows + sx) / (2 * sx) * diff.shape[1]).astype(int), 0, diff.shape[1] - 1)
    seam_cost = float(diff[np.arange(len(path_cols)), path_cols].mean())

    sa = _structure(a_win)
    sb = _structure(b_win)
    ncc_window = _ncc(sa, sb)
    ga = np.hypot(cv2.Sobel(sa, cv2.CV_32F, 1, 0), cv2.Sobel(sa, cv2.CV_32F, 0, 1))
    gb = np.hypot(cv2.Sobel(sb, cv2.CV_32F, 1, 0), cv2.Sobel(sb, cv2.CV_32F, 0, 1))
    grad_corr = _ncc(ga, gb)

    flow = None
    if with_flow:
        fx_half, fy = half + 10.0, 50.0
        a_f = _patch(A, la, ya, fx_half, -fy, fy, scale=scale, dpitch=dpitch)
        b_f = _patch(B, lb, yaw_b, fx_half, -fy, fy)
        f = _flow(a_f, b_f)
        f_small = cv2.resize(f, (FLOW_W, FLOW_H), interpolation=cv2.INTER_AREA)
        flow = {
            "w": FLOW_W,
            "h": FLOW_H,
            "x_half": fx_half,
            "pitch_lo": -fy,
            "pitch_hi": fy,
            "data": base64.b64encode(f_small.astype(np.float32).tobytes()).decode(),
            "max_deg": float(np.abs(f_small).max()),
        }

    quality = float(np.clip(
        0.45 * (ncc_window + 1) / 2 + 0.25 * (grad_corr + 1) / 2 + 0.2 * math.exp(-color_de / 25) + 0.1 * math.exp(-seam_cost / 15),
        0, 1))
    out = {
        "key": key,
        "a": a,
        "b": b,
        "yaw_a": round(ya, 3),
        "yaw_b": round(float(wrap360(yaw_b)), 3),
        "yaw_a_view": float(yaw_a),
        "yaw_b_view": float(yaw_b),
        "width": float(width),
        "align": {"scale": round(scale, 4), "dpitch": round(dpitch, 3), "dyaw_folded": round(dyaw, 3)},
        "color": color,
        "seam": [round(float(v), 3) for v in seam],
        "seam_pitch": list(SEAM_PITCH),
        "flow": flow,
        "scores": {
            "ncc_identity": round(ncc_id, 4),
            "ncc_aligned": round(ncc_al, 4),
            "ncc_window": round(ncc_window, 4),
            "grad_corr": round(grad_corr, 4),
            "color_de": round(color_de, 3),
            "seam_cost": round(seam_cost, 3),
            "quality": round(quality, 4),
        },
    }
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(out))
    return out


def decode_flow(flow: dict | None) -> np.ndarray | None:
    if not flow:
        return None
    arr = np.frombuffer(base64.b64decode(flow["data"]), dtype=np.float32)
    return arr.reshape(flow["h"], flow["w"], 2)
