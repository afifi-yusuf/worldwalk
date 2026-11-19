"""Procedural equirectangular panoramas.

Used for offline demos, tests and ground-truth experiments: because we know
exactly how each scene was made, we can generate a second panorama with a
known yaw/pitch/zoom offset and check that alignment recovers it.

Biomes: city, desert, forest, snow, coast. Each has a road through the camera
so panoramas share the "road converging to the horizon" structure that makes
real street-level transitions work.
"""

from __future__ import annotations

import numpy as np

from .. import config

BIOMES = ("city", "desert", "forest", "snow", "coast")

_PALETTES = {
    #          zenith            horizon           ground           objects
    "city": ((70, 120, 200), (190, 210, 230), (95, 95, 92), [(150, 140, 130), (120, 110, 105), (180, 170, 150), (90, 100, 115)]),
    "desert": ((60, 110, 200), (235, 215, 185), (205, 165, 115), [(185, 120, 75), (160, 100, 60), (210, 150, 95)]),
    "forest": ((80, 130, 190), (200, 220, 225), (70, 95, 50), [(35, 80, 35), (50, 100, 40), (30, 65, 40)]),
    "snow": ((40, 90, 170), (200, 215, 235), (232, 236, 242), [(110, 105, 110), (90, 90, 100), (130, 120, 115)]),
    "coast": ((60, 130, 215), (210, 225, 240), (190, 175, 140), [(90, 130, 70), (110, 140, 80)]),
}


def _periodic_noise(rng, h, w, cells_y, cells_x):
    import cv2

    small = rng.standard_normal((cells_y, cells_x)).astype(np.float32)
    tiled = np.concatenate([small, small, small], axis=1)
    big = cv2.resize(tiled, (3 * w, h), interpolation=cv2.INTER_CUBIC)
    return big[:, w : 2 * w]


def _skyline(rng, yaw_deg, octaves=6, base=4.0, amp=6.0, rough=0.55):
    out = np.full_like(yaw_deg, base, dtype=np.float64)
    a = amp
    for k in range(octaves):
        freq = 2 ** k + rng.integers(0, 2 ** k + 1)
        out += a * np.sin(np.radians(yaw_deg) * freq + rng.uniform(0, 2 * np.pi))
        a *= rough
    return out


def generate(biome: str, seed: int = 0, width: int = config.PANO_W) -> np.ndarray:
    """Render at half resolution and upscale (4x faster, plenty for tests)."""
    import cv2

    small = _generate(biome, seed, width // 2)
    return cv2.resize(small, (width, width // 2), interpolation=cv2.INTER_CUBIC)


def _generate(biome: str, seed: int, width: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    h, w = width // 2, width
    yaw = (np.arange(w) + 0.5) / w * 360.0 - 180.0
    pitch = 90.0 - (np.arange(h) + 0.5) / h * 180.0
    Y, P = np.meshgrid(yaw, pitch)
    zen, hor, ground_c, obj_cols = (np.array(c, np.float64) if i < 3 else c for i, c in enumerate(_PALETTES[biome]))
    jitter = rng.uniform(-12, 12, 3)

    # Sky: gradient, clouds and a sun glow.
    t = np.clip(P / 70.0, 0, 1)[..., None] ** 0.7
    img = hor + jitter + (zen - hor) * t
    clouds = np.clip(_periodic_noise(rng, h, w, 8, 24) * 0.9 + _periodic_noise(rng, h, w, 24, 72) * 0.4 - 0.4, 0, 1)
    cloud_amt = rng.uniform(0.2, 0.9) * clouds * (P > 2)
    img = img * (1 - cloud_amt[..., None]) + 245 * cloud_amt[..., None]
    sun_yaw, sun_pitch = rng.uniform(-180, 180), rng.uniform(15, 55)
    ang = np.degrees(np.arccos(np.clip(
        np.cos(np.radians(P)) * np.cos(np.radians(sun_pitch)) * np.cos(np.radians(Y - sun_yaw))
        + np.sin(np.radians(P)) * np.sin(np.radians(sun_pitch)), -1, 1)))
    img += (np.exp(-ang / 6.0) * 120 + np.exp(-ang / 30.0) * 30)[..., None] * (P > 0)[..., None]

    # Ground: textured plane with a straight road through the camera.
    cam_h = 2.0
    road_yaw = rng.uniform(-180, 180)
    below = P < -0.05
    dist = np.where(below, cam_h / np.tan(np.radians(np.clip(-P, 0.05, 90))), 1e4)
    perp = dist * np.sin(np.radians(Y - road_yaw))
    along = dist * np.cos(np.radians(Y - road_yaw))
    tex = _periodic_noise(rng, h, w, 64, 256) * 10 + _periodic_noise(rng, h, w, 16, 64) * 14
    ground = ground_c + jitter * 0.5 + tex[..., None]
    road_w = {"city": 7.0, "desert": 4.0, "forest": 3.5, "snow": 4.0, "coast": 4.5}[biome]
    road = below & (np.abs(perp) < road_w)
    asphalt = np.array([70, 70, 74]) + tex[..., None] * 0.5
    if biome in ("forest",):
        asphalt = np.array([120, 100, 75]) + tex[..., None] * 0.8  # dirt track
    ground = np.where(road[..., None], asphalt, ground)
    dash = road & (dist > 4.0) & (np.abs(perp) < 0.12) & ((np.abs(along) % 6.0) < 3.0) & (biome != "forest")
    ground = np.where(dash[..., None], np.array([230, 225, 200]), ground)
    if biome == "city":
        curb = below & (np.abs(np.abs(perp) - road_w - 1.5) < 1.5)
        ground = np.where(curb[..., None], np.array([150, 148, 140]) + tex[..., None] * 0.3, ground)
    if biome == "coast":
        sea_yaw = road_yaw + 90 + rng.uniform(-30, 30)
        sea = below & (np.cos(np.radians(Y - sea_yaw)) > 0.25) & (np.abs(perp) > road_w + 3)
        depth = np.clip(-P / 30, 0, 1)[..., None]
        water = np.array([40, 95, 150]) * depth + np.array([120, 160, 195]) * (1 - depth) + tex[..., None] * 0.6
        ground = np.where(sea[..., None], water, ground)
    fog = np.exp(-dist / 900.0)[..., None]
    ground = ground * fog + hor * (1 - fog)
    img = np.where(below[..., None], ground, img)

    # Objects on the skyline.
    gap = np.minimum(np.abs((Y - road_yaw + 180) % 360 - 180), np.abs((Y - road_yaw) % 360 - 180))

    def paint(mask, color):
        nonlocal img
        img = np.where(mask[..., None], color, img)

    if biome == "city":
        bldgs = []
        for _ in range(int(rng.integers(26, 40))):
            c = rng.uniform(-180, 180)
            if min(abs((c - road_yaw + 180) % 360 - 180), abs((c - road_yaw) % 360 - 180)) < 12:
                continue
            bldgs.append((rng.uniform(15, 90), c, rng.uniform(4, 16), rng.uniform(8, 70)))
        for d, c, half, height in sorted(bldgs, reverse=True):
            dy = (Y - c + 180) % 360 - 180
            base = -np.degrees(np.arctan(cam_h / d))
            top = np.degrees(np.arctan((height - cam_h) / d))
            m = (np.abs(dy) < half) & (P > base) & (P < top)
            col = np.array(obj_cols[rng.integers(len(obj_cols))], np.float64) + rng.uniform(-20, 20, 3)
            ww, wh = rng.uniform(1.2, 2.4), rng.uniform(1.4, 2.6)
            win = ((dy / ww) % 1 < 0.55) & (((P - base) / wh) % 1 < 0.5) & (P > base + 1.5)
            shade = (1.0 - 0.25 * (dy / half)) [..., None]
            paint(m, col * shade)
            lit = rng.uniform(0, 1, size=P.shape) < 0.15
            paint(m & win, np.where(lit[..., None], np.array([240, 220, 150]), col * 0.45))
    elif biome in ("desert", "snow", "coast"):
        amp = {"desert": 3.0, "snow": 9.0, "coast": 3.5}[biome]
        base_e = {"desert": 2.5, "snow": 14.0, "coast": 3.0}[biome]
        for layer in range(2):
            e = _skyline(rng, yaw, base=base_e * (1 - 0.4 * layer), amp=amp * (1 - 0.3 * layer))
            if biome == "desert":  # flat-topped mesas
                e = np.minimum(e, np.percentile(e, 70) + rng.uniform(0, 1.5))
            m = (P > -0.3) & (P < e[None, :])
            col = np.array(obj_cols[layer % len(obj_cols)], np.float64)
            haze = 0.55 if layer == 0 else 0.0
            col = col * (1 - haze) + hor * haze
            strata = (np.sin(P * 2.2 + _periodic_noise(rng, h, w, 4, 32) * 2) * 8)[..., None]
            layer_img = col + strata
            if biome == "snow":
                snowline = e[None, :] * rng.uniform(0.45, 0.65)
                layer_img = np.where((P > snowline)[..., None], np.array([240, 242, 248]) + strata, layer_img)
            paint(m, layer_img)
        if biome == "coast":
            for _ in range(8):
                c, d, half = rng.uniform(-180, 180), rng.uniform(30, 120), rng.uniform(1.5, 4)
                dy = (Y - c + 180) % 360 - 180
                top = np.degrees(np.arctan(6 / d))
                m = (np.abs(dy) < half) & (P > -np.degrees(np.arctan(cam_h / d))) & (P < top) & (gap > 6)
                paint(m, np.array([235, 230, 220]) - (dy / half)[..., None] * 15)
    elif biome == "forest":
        for _ in range(int(rng.integers(140, 220))):
            c = rng.uniform(-180, 180)
            if min(abs((c - road_yaw + 180) % 360 - 180), abs((c - road_yaw) % 360 - 180)) < 5:
                continue
            d = rng.uniform(8, 70)
            height = rng.uniform(8, 25)
            base = -np.degrees(np.arctan(cam_h / d))
            top = np.degrees(np.arctan((height - cam_h) / d))
            half = np.degrees(np.arctan(rng.uniform(1.5, 3.5) / d))
            dy = (Y - c + 180) % 360 - 180
            frac = np.clip((P - base) / max(top - base, 1e-3), 0, 1)
            crown = (np.abs(dy) < half * (1.15 - frac)) & (P > base + (top - base) * 0.25) & (P < top)
            trunk = (np.abs(dy) < half * 0.12) & (P > base) & (P < base + (top - base) * 0.3)
            col = np.array(obj_cols[rng.integers(len(obj_cols))], np.float64) * rng.uniform(0.7, 1.2)
            paint(trunk, np.array([70, 50, 35]))
            paint(crown, col + _periodic_noise(rng, h, w, 32, 128)[..., None] * 10)

    return np.clip(img, 0, 255).astype(np.uint8)


def transformed_copy(pano: np.ndarray, dyaw: float = 0.0, dpitch: float = 0.0, zoom: float = 1.0,
                     center_yaw: float = 0.0) -> np.ndarray:
    """Re-render ``pano`` with a known offset, for alignment ground truth.

    Output(yaw, pitch) = input(center_yaw + (yaw - center_yaw) * zoom + dyaw,
    pitch * zoom + dpitch), i.e. a local similarity in yaw/pitch coordinates.
    """
    from ..geometry import sample_equirect

    h, w = pano.shape[:2]
    yaw = (np.arange(w) + 0.5) / w * 360.0 - 180.0
    pitch = 90.0 - (np.arange(h) + 0.5) / h * 180.0
    Y, P = np.meshgrid(yaw, pitch)
    rel = (Y - center_yaw + 180) % 360 - 180
    return sample_equirect(pano, center_yaw + rel * zoom + dyaw, np.clip(P * zoom + dpitch, -90, 90))
