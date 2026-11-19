"""Reference renderer for journeys (mirrors ``web/js/shaders.js``).

Used for offline evaluation, for baking long panoramas to image files and for
the two blending methods that are too heavy for the real-time shader:

* ``pyramid`` – true Burt & Adelson Laplacian-pyramid blending around the seam
                (the shader's ``multiband`` approximates this with mipmaps);
* ``poisson`` – gradient-domain blending (Pérez et al. 2003): solve for the
                image whose gradients come from A left of the seam and from B
                right of it.

Per-pixel semantics shared with the shader
-----------------------------------------
For a pixel at global yaw Φ and pitch φ, let transition i be the nearest one,
x = Φ - C_i and W its width. Geometric progress ``t = 0.5 - 0.5 cos(π
clamp(x / W + 0.5))``. With displacement ``D(p) = M(p + F(p)) - p`` (similarity
M and residual flow F, both optional) A is sampled at ``p + t D(p)`` and B at
``p - (1 - t) D(p)``, so both depict the same structure while the geometry
morphs from A's to B's. The blend weight of B depends on the method; colour
correction pulls both sides towards their midpoint statistics over a window
``color_window`` times wider than W.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .geometry import level_matrix, perspective_dirs, sample_equirect, yaw_pitch_from_dir
from .store import load_pano
from .transitions import decode_flow

METHODS = ("cut", "linear", "cosine", "multiband", "seam", "seam_multiband", "pyramid", "poisson")
SHADER_METHODS = ("cut", "linear", "cosine", "multiband", "seam", "seam_multiband")
ALIGN_MODES = ("none", "similarity", "flow")


@dataclass
class Options:
    method: str = "multiband"
    align: str = "similarity"
    color: bool = True
    linear_light: bool = True
    width_scale: float = 1.0
    color_window: float = 2.0
    seam_width: float = 6.0
    bands: int = 5


def to_linear(x):
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def to_srgb(x):
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * np.power(x, 1 / 2.4) - 0.055)


class JourneyRenderer:
    def __init__(self, journey: dict):
        self.j = journey
        self.segs = journey["segments"]
        self.trans = journey["transitions"]
        self.centers = np.array([t["center"] for t in self.trans], dtype=np.float64)
        self._img: dict[int, np.ndarray] = {}
        self._flow = [decode_flow(t.get("flow")) for t in self.trans]

    # -- sampling -----------------------------------------------------------
    def _pano(self, k: int) -> np.ndarray:
        if k not in self._img:
            self._img[k] = load_pano(self.segs[k]["pano"]).astype(np.float32) / 255.0
        return self._img[k]

    def sample(self, k: int, local_yaw, pitch) -> np.ndarray:
        lv = level_matrix(self.segs[k].get("level"))
        return sample_equirect(self._pano(k), local_yaw, np.clip(pitch, -90, 90), lv)

    def _flow_at(self, i: int, x, y):
        f = self._flow[i]
        t = self.trans[i]
        if f is None:
            return np.zeros(x.shape + (2,), np.float32)
        fl = t["flow"]
        u = (x + fl["x_half"]) / (2 * fl["x_half"]) * fl["w"] - 0.5
        v = (fl["pitch_hi"] - y) / (fl["pitch_hi"] - fl["pitch_lo"]) * fl["h"] - 0.5
        inside = (u > -0.5) & (u < fl["w"] - 0.5) & (v > -0.5) & (v < fl["h"] - 0.5)
        out = cv2.remap(f, u.astype(np.float32), v.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        return out * inside[..., None]

    def displacement(self, i: int, x, y, align: str):
        t = self.trans[i]
        dx = np.zeros_like(x)
        dy = np.zeros_like(y)
        if align == "none":
            return dx, dy
        if align == "flow":
            f = self._flow_at(i, x, y)
            px, py = x + f[..., 0], y + f[..., 1]
        else:
            px, py = x, y
        s = t["align"]["scale"]
        return s * px - x, s * py + t["align"]["dpitch"] - y

    def correct(self, k: int, rgb_lin, phi, opt: Options):
        """Colour-correct samples of segment k at global yaw phi (linear RGB)."""
        if not opt.color:
            return rgb_lin
        out = rgb_lin
        for i, side in ((k, "a"), (k - 1, "b")):
            if i < 0 or i >= len(self.trans):
                continue
            t = self.trans[i]
            wc = t["width"] * opt.width_scale * opt.color_window / 2.0
            x = phi - t["center"]
            if side == "a":
                c = np.clip((x + wc) / wc, 0, 1)
            else:
                c = np.clip((wc - x) / wc, 0, 1)
            if not np.any(c > 0):
                continue
            col = t["color"]
            mu_s = np.array(col["mu_" + side])
            sd_s = np.array(col["sd_" + side])
            mu_m = (np.array(col["mu_a"]) + np.array(col["mu_b"])) / 2
            sd_m = np.sqrt(np.array(col["sd_a"]) * np.array(col["sd_b"]))
            gain = np.clip(sd_m / np.maximum(sd_s, 1e-4), 0.5, 2.0)
            c = c[..., None]
            out = (out - mu_s) * (1 + c * (gain - 1)) + mu_s + c * (mu_m - mu_s)
        return out

    # -- frame rendering ----------------------------------------------------
    def render_dirs(self, phi: np.ndarray, pitch: np.ndarray, opt: Options) -> np.ndarray:
        """Render at arrays of global yaw / pitch (degrees) -> uint8 RGB."""
        out = np.zeros(phi.shape + (3,), np.float32)
        if len(self.trans) == 0:
            rgb = self.sample(0, phi + self.segs[0]["offset"], pitch)
            return (np.clip(rgb, 0, 1) * 255 + 0.5).astype(np.uint8)
        nearest = np.argmin(np.abs(phi[..., None] - self.centers), axis=-1)
        for i in np.unique(nearest):
            part = nearest == i
            out[part] = self._render_transition(int(i), phi, pitch, opt)[part]
        return (np.clip(out, 0, 1) * 255 + 0.5).astype(np.uint8)

    def _render_transition(self, i: int, phi, pitch, opt: Options, layers: bool = False):
        t = self.trans[i]
        W = t["width"] * opt.width_scale
        x = phi - t["center"]
        y = pitch
        tg = 0.5 - 0.5 * np.cos(np.pi * np.clip(x / W + 0.5, 0, 1))
        dx, dy = self.displacement(i, x, y, opt.align)
        ax, ay = x + tg * dx, y + tg * dy
        bx, by = x - (1 - tg) * dx, y - (1 - tg) * dy
        A = to_linear(self.sample(i, t["yaw_a"] + ax, ay))
        B = to_linear(self.sample(i + 1, t["yaw_b"] + bx, by))
        A = self.correct(i, A, phi, opt)
        B = self.correct(i + 1, B, phi, opt)
        if not opt.linear_light:
            A, B = to_srgb(A), to_srgb(B)
        seam = np.interp(y, np.linspace(*t["seam_pitch"], len(t["seam"])), t["seam"])
        m = opt.method
        if m == "cut":
            res = np.where((x > 0)[..., None], B, A)
        elif m == "linear":
            w = np.clip(x / W + 0.5, 0, 1)[..., None]
            res = A * (1 - w) + B * w
        elif m == "cosine":
            res = A * (1 - tg[..., None]) + B * tg[..., None]
        elif m == "seam":
            w = _smoothstep((x - seam) / opt.seam_width + 0.5)[..., None]
            res = A * (1 - w) + B * w
        elif m in ("multiband", "seam_multiband"):
            res = self._mip_multiband(A, B, x, seam if m == "seam_multiband" else 0 * x, W, opt.bands)
        elif m == "pyramid":
            mask = (x > seam).astype(np.float32)
            res = _pyramid_blend(A, B, mask, opt.bands + 1)
        elif m == "poisson":
            res = _poisson_blend(A, B, x, seam, W)
        else:
            raise ValueError(f"unknown method {m}")
        out = to_srgb(res) if opt.linear_light else np.clip(res, 0, 1)
        if layers:
            fix = (lambda v: to_srgb(v)) if opt.linear_light else (lambda v: np.clip(v, 0, 1))
            return fix(A), fix(B), out, x, tg
        return out

    def transition_layers(self, i: int, ppd: float = 3.0, half: float = 60.0, pitch_lo: float = -45,
                          pitch_hi: float = 45, opt: Options | None = None):
        """(A, B, result, x, t) on an equirect strip around transition i, for metrics."""
        opt = opt or Options()
        c = self.trans[i]["center"]
        nw, nh = int(2 * half * ppd), int((pitch_hi - pitch_lo) * ppd)
        xs = c - half + (np.arange(nw) + 0.5) / ppd
        ys = pitch_hi - (np.arange(nh) + 0.5) / ppd
        P, Y = np.meshgrid(xs, ys)
        return self._render_transition(i, P, Y, opt, layers=True)

    def _mip_multiband(self, A, B, x, center, W, bands):
        """Band-limited blend: band k blends over W * 2^(k - bands + 1).

        Gaussian levels come from repeated blurring (the shader reads mipmaps).
        """
        res = np.zeros_like(A)
        ga, gb = A, B
        for k in range(bands):
            na = cv2.GaussianBlur(ga, (0, 0), 2 ** k)
            nb = cv2.GaussianBlur(gb, (0, 0), 2 ** k)
            wk = W * 2.0 ** (k - bands + 1)
            w = _smoothstep((x - center) / wk + 0.5)[..., None]
            res += (ga - na) * (1 - w) + (gb - nb) * w
            ga, gb = na, nb
        w = _smoothstep((x - center) / W + 0.5)[..., None]
        return res + ga * (1 - w) + gb * w

    def render_strip(self, phi0: float, phi1: float, ppd: float = 4.0, pitch_lo: float = -60, pitch_hi: float = 60,
                     opt: Options | None = None) -> np.ndarray:
        opt = opt or Options()
        nw = int(round((phi1 - phi0) * ppd))
        nh = int(round((pitch_hi - pitch_lo) * ppd))
        xs = phi0 + (np.arange(nw) + 0.5) / ppd
        ys = pitch_hi - (np.arange(nh) + 0.5) / ppd
        P, Y = np.meshgrid(xs, ys)
        if opt.method in ("pyramid", "poisson"):
            # Pyramid/Poisson need full rectangles; render per-transition chunks.
            out = np.zeros((nh, nw, 3), np.uint8)
            bounds = np.r_[-np.inf, (self.centers[:-1] + self.centers[1:]) / 2, np.inf]
            for i in range(len(self.trans)):
                cols = np.nonzero((xs >= bounds[i]) & (xs < bounds[i + 1]))[0]
                if len(cols):
                    sub = self.render_dirs(P[:, cols], Y[:, cols], opt)
                    out[:, cols] = sub
            return out
        return self.render_dirs(P, Y, opt)

    def render_view(self, yaw: float, pitch: float = 0.0, hfov: float = 90.0, w: int = 640, h: int = 400,
                    opt: Options | None = None) -> np.ndarray:
        opt = opt or Options()
        d = perspective_dirs(w, h, hfov, 0.0, pitch)
        dyaw, p = yaw_pitch_from_dir(d)
        return self.render_dirs(yaw + dyaw, p, opt)


def _smoothstep(v):
    v = np.clip(v, 0, 1)
    return v * v * (3 - 2 * v)


def _pyramid_blend(A, B, mask, levels):
    ga, gb, gm = [A], [B], [mask]
    for _ in range(levels):
        if min(ga[-1].shape[:2]) < 8:
            break
        ga.append(cv2.pyrDown(ga[-1]))
        gb.append(cv2.pyrDown(gb[-1]))
        gm.append(cv2.pyrDown(gm[-1]))
    n = len(ga)
    res = ga[-1] * (1 - gm[-1][..., None]) + gb[-1] * gm[-1][..., None]
    for k in range(n - 2, -1, -1):
        size = (ga[k].shape[1], ga[k].shape[0])
        la = ga[k] - cv2.pyrUp(ga[k + 1], dstsize=size)
        lb = gb[k] - cv2.pyrUp(gb[k + 1], dstsize=size)
        m = gm[k][..., None]
        res = cv2.pyrUp(res, dstsize=size) + la * (1 - m) + lb * m
    return res


def _poisson_blend(A, B, x, seam, W):
    """Gradient-domain blend inside the window (Pérez et al. 2003).

    The guidance field takes A's gradients on edges left of the seam, B's on
    edges right of it, and their average on edges that cross it; we solve
    Δf = div(G) with Dirichlet values from a cosine cross-fade on the border.
    """
    from scipy.sparse import diags, eye, kron
    from scipy.sparse.linalg import factorized

    h, w = x.shape
    tg = 0.5 - 0.5 * np.cos(np.pi * np.clip(x / W + 0.5, 0, 1))
    base = A * (1 - tg[..., None]) + B * tg[..., None]
    region = np.abs(x) < W / 2
    if region.sum() < 16 or h < 3 or w < 3:
        return base
    cols = np.nonzero(region.any(axis=0))[0]
    c0, c1 = max(cols[0], 1), min(cols[-1], w - 2)
    if c1 - c0 < 3:
        return base
    m = x > seam
    # Forward-difference gradients on horizontal (gx) and vertical (gy) edges.
    ml, mr = m[:, :-1], m[:, 1:]
    mu, md = m[:-1, :], m[1:, :]

    def pick(ga, gb, m0, m1):
        both_b = (m0 & m1)[..., None]
        both_a = (~m0 & ~m1)[..., None]
        return np.where(both_b, gb, np.where(both_a, ga, 0.5 * (ga + gb)))

    gx = pick(np.diff(A, axis=1), np.diff(B, axis=1), ml, mr)  # (h, w-1, 3)
    gy = pick(np.diff(A, axis=0), np.diff(B, axis=0), mu, md)  # (h-1, w, 3)
    # div G at pixel (r, c) = gx[r, c] - gx[r, c-1] + gy[r, c] - gy[r-1, c]
    rows = slice(1, h - 1)
    cs = slice(c0, c1 + 1)
    div = (gx[rows, c0 : c1 + 1] - gx[rows, c0 - 1 : c1]
           + gy[1:, cs][: h - 2] - gy[:-1, cs][: h - 2])
    hh, ww = h - 2, c1 - c0 + 1
    d2 = lambda n: diags([np.ones(n - 1), -2 * np.ones(n), np.ones(n - 1)], [-1, 0, 1])
    L = (kron(eye(hh), d2(ww)) + kron(d2(hh), eye(ww))).tocsc()
    solve = factorized(L)
    out = base.copy()
    for ch in range(3):
        f = base[..., ch]
        rhs = div[..., ch].copy()
        rhs[0, :] -= f[0, cs]
        rhs[-1, :] -= f[-1, cs]
        rhs[:, 0] -= f[rows, c0 - 1]
        rhs[:, -1] -= f[rows, c1 + 1]
        out[rows, cs, ch] = solve(rhs.reshape(-1)).reshape(hh, ww)
    return np.clip(out, 0, 1)


def method_sheet(journey: dict, i: int = 0, conditions: list[dict] | None = None, ppd: float = 3.0,
                 half: float = 55.0, pitch_lo: float = -40.0, pitch_hi: float = 40.0) -> np.ndarray:
    """Stack transition i rendered under several conditions, labelled — for reports."""
    conditions = conditions or [
        {"method": m, "align": "similarity", "color": True} for m in METHODS
    ]
    r = JourneyRenderer(journey)
    c = journey["transitions"][i]["center"]
    rows = []
    for cond in conditions:
        opt = Options(method=cond["method"], align=cond.get("align", "similarity"), color=cond.get("color", True))
        img = r.render_strip(c - half, c + half, ppd, pitch_lo, pitch_hi, opt).copy()
        label = f"{cond['method']} | {opt.align} | {'colour' if opt.color else 'no colour'}"
        cv2.rectangle(img, (0, 0), (12 + 9 * len(label), 26), (0, 0, 0), -1)
        cv2.putText(img, label, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        rows.append(img)
        rows.append(np.full((3, img.shape[1], 3), 255, np.uint8))
    return np.concatenate(rows[:-1], axis=0)
