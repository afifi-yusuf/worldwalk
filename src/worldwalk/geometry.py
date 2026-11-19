"""Spherical geometry for equirectangular panoramas.

Conventions (mirrored in ``web/js/shaders.js``; keep the two in sync):

* Directions are unit vectors in a right-handed, y-up frame. ``+z`` is the
  panorama's forward direction (image centre), ``+x`` points right, ``+y`` up.
* ``yaw`` (degrees) increases to the right (clockwise seen from above);
  yaw 0 is the image centre. ``pitch`` (degrees) is +90 straight up.
* Equirectangular texture coordinates: ``u = 0.5 + yaw / 360 (mod 1)`` and
  ``v = 0.5 - pitch / 180`` (v = 0 is the top row).
* A pano may carry a *levelling* rotation ``R`` (3x3, row-major in the
  manifest) mapping directions in the original image frame to a gravity-aligned
  frame. To sample the levelled pano in direction ``d`` we read the original
  image at ``R.T @ d``.
"""

from __future__ import annotations

import math

import cv2
import numpy as np

DEG = math.pi / 180.0


def wrap_deg(a):
    """Wrap angle(s) to [-180, 180)."""
    return (np.asarray(a) + 180.0) % 360.0 - 180.0


def wrap360(a):
    return np.asarray(a) % 360.0


def dir_from_yaw_pitch(yaw_deg, pitch_deg) -> np.ndarray:
    yaw = np.asarray(yaw_deg, dtype=np.float64) * DEG
    pitch = np.asarray(pitch_deg, dtype=np.float64) * DEG
    cp = np.cos(pitch)
    return np.stack([cp * np.sin(yaw), np.sin(pitch), cp * np.cos(yaw)], axis=-1)


def yaw_pitch_from_dir(d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    d = np.asarray(d, dtype=np.float64)
    yaw = np.arctan2(d[..., 0], d[..., 2]) / DEG
    pitch = np.arcsin(np.clip(d[..., 1] / np.linalg.norm(d, axis=-1), -1.0, 1.0)) / DEG
    return yaw, pitch


def rot_y(yaw_deg: float) -> np.ndarray:
    """Rotation turning the forward axis right by ``yaw_deg``."""
    c, s = math.cos(yaw_deg * DEG), math.sin(yaw_deg * DEG)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float64)


def rot_x(pitch_deg: float) -> np.ndarray:
    """Rotation tilting the forward axis up by ``pitch_deg``."""
    c, s = math.cos(pitch_deg * DEG), math.sin(pitch_deg * DEG)
    return np.array([[1, 0, 0], [0, c, s], [0, -s, c]], dtype=np.float64)


def rot_z(roll_deg: float) -> np.ndarray:
    c, s = math.cos(roll_deg * DEG), math.sin(roll_deg * DEG)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float64)


def rotation_between(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Smallest rotation taking unit vector ``a`` onto unit vector ``b``."""
    a = a / np.linalg.norm(a)
    b = b / np.linalg.norm(b)
    v = np.cross(a, b)
    c = float(np.dot(a, b))
    if np.linalg.norm(v) < 1e-12:
        if c > 0:
            return np.eye(3)
        # 180 degrees: rotate about any axis orthogonal to a.
        axis = np.cross(a, [1.0, 0.0, 0.0])
        if np.linalg.norm(axis) < 1e-6:
            axis = np.cross(a, [0.0, 0.0, 1.0])
        axis /= np.linalg.norm(axis)
        return 2.0 * np.outer(axis, axis) - np.eye(3)
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx * (1.0 / (1.0 + c))


def level_matrix(level) -> np.ndarray | None:
    """Manifest ``level`` field (9 floats or None) -> 3x3 matrix or None."""
    if level is None:
        return None
    m = np.asarray(level, dtype=np.float64).reshape(3, 3)
    if np.allclose(m, np.eye(3), atol=1e-9):
        return None
    return m


def sample_equirect(
    pano: np.ndarray,
    yaw_deg: np.ndarray,
    pitch_deg: np.ndarray,
    level: np.ndarray | None = None,
    interpolation: int = cv2.INTER_LINEAR,
) -> np.ndarray:
    """Sample ``pano`` (H x W x C) at arrays of yaw/pitch (degrees).

    Handles horizontal wrap-around. ``level`` is the levelling rotation; the
    returned samples are as seen in the levelled frame.
    """
    yaw = np.asarray(yaw_deg, dtype=np.float64)
    pitch = np.asarray(pitch_deg, dtype=np.float64)
    if level is not None:
        d = dir_from_yaw_pitch(yaw, pitch) @ level  # == (level.T @ d.T).T
        yaw, pitch = yaw_pitch_from_dir(d)
    h, w = pano.shape[:2]
    u = (0.5 + yaw / 360.0) % 1.0
    v = 0.5 - pitch / 180.0
    map_x = (u * w - 0.5).astype(np.float32)
    map_y = np.clip(v * h - 0.5, 0, h - 1).astype(np.float32)
    # BORDER_WRAP handles the u=0/1 seam; v is clamped above so the vertical
    # wrap never kicks in except within half a pixel of the poles.
    return cv2.remap(pano, map_x, map_y, interpolation, borderMode=cv2.BORDER_WRAP)


def perspective_dirs(
    out_w: int, out_h: int, hfov_deg: float, yaw_deg: float = 0.0, pitch_deg: float = 0.0
) -> np.ndarray:
    """Unit ray directions (out_h x out_w x 3) for a pinhole camera."""
    tx = math.tan(hfov_deg * DEG / 2.0)
    ty = tx * out_h / out_w
    xs = ((np.arange(out_w) + 0.5) / out_w * 2.0 - 1.0) * tx
    ys = (1.0 - (np.arange(out_h) + 0.5) / out_h * 2.0) * ty
    gx, gy = np.meshgrid(xs, ys)
    rays = np.stack([gx, gy, np.ones_like(gx)], axis=-1)
    rays /= np.linalg.norm(rays, axis=-1, keepdims=True)
    r = rot_y(yaw_deg) @ rot_x(pitch_deg)
    return rays @ r.T


def render_perspective(
    pano: np.ndarray,
    yaw_deg: float,
    pitch_deg: float = 0.0,
    hfov_deg: float = 90.0,
    out_w: int = 224,
    out_h: int = 224,
    level: np.ndarray | None = None,
) -> np.ndarray:
    d = perspective_dirs(out_w, out_h, hfov_deg, yaw_deg, pitch_deg)
    yaw, pitch = yaw_pitch_from_dir(d)
    return sample_equirect(pano, yaw, pitch, level)


def local_grid(
    yaw_center: float,
    yaw_half: float,
    pitch_lo: float,
    pitch_hi: float,
    px_per_deg: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Yaw/pitch grids (degrees) for an equirectangular patch.

    Rows go from ``pitch_hi`` (top) to ``pitch_lo`` (bottom).
    """
    nw = max(2, int(round(2 * yaw_half * px_per_deg)))
    nh = max(2, int(round((pitch_hi - pitch_lo) * px_per_deg)))
    xs = yaw_center + (np.arange(nw) + 0.5) / nw * 2 * yaw_half - yaw_half
    ys = pitch_hi - (np.arange(nh) + 0.5) / nh * (pitch_hi - pitch_lo)
    return np.meshgrid(xs, ys)


def equirect_patch(
    pano: np.ndarray,
    yaw_center: float,
    yaw_half: float = 45.0,
    pitch_lo: float = -45.0,
    pitch_hi: float = 45.0,
    px_per_deg: float = 2.0,
    level: np.ndarray | None = None,
) -> np.ndarray:
    gy, gp = local_grid(yaw_center, yaw_half, pitch_lo, pitch_hi, px_per_deg)
    return sample_equirect(pano, gy, gp, level)


def rotate_equirect(pano: np.ndarray, r: np.ndarray, out_w: int | None = None) -> np.ndarray:
    """Resample a whole pano so that the output in direction d shows input at r.T @ d."""
    h, w = pano.shape[:2]
    out_w = out_w or w
    out_h = out_w // 2
    xs = (np.arange(out_w) + 0.5) / out_w * 360.0 - 180.0
    ys = 90.0 - (np.arange(out_h) + 0.5) / out_h * 180.0
    gy, gp = np.meshgrid(xs, ys)
    return sample_equirect(pano, gy, gp, r)


def haversine_m(lat1, lon1, lat2, lon2):
    """Great-circle distance in metres (vectorised)."""
    lat1, lon1, lat2, lon2 = (np.asarray(x, dtype=np.float64) * DEG for x in (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * 6371000.0 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))
