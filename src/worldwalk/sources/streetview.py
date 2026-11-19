"""Google Street View Static API — paid fallback for specific places.

The Static API only returns perspective crops (max 640x640), so each
panorama is assembled from six cube faces (four around the horizon plus up
and down). That is 6 billed requests per panorama, about $0.04 at the
standard $7 / 1000 rate. Metadata lookups are free.

Two guards stop accidental spending:
* ``--budget`` caps billed requests per command (default 60 → 10 panos);
* a lifetime counter in ``data/streetview_usage.json`` refuses to go past
  ``WORLDWALK_GSV_MAX_TOTAL`` (default 600 requests) unless raised.

Google's terms restrict long-term storage of Street View imagery; keep these
panos for research use and delete them when the project ends.
"""

from __future__ import annotations

import json
import os
import time

import cv2
import numpy as np

from .. import config
from ..geometry import rot_x, rot_y
from ..store import decode_image
from .common import Candidate, get_with_retry, http_client

STATIC = "https://maps.googleapis.com/maps/api/streetview"
META = "https://maps.googleapis.com/maps/api/streetview/metadata"
FACES = [(0, 0), (90, 0), (180, 0), (270, 0), (0, 90), (0, -90)]  # (heading, pitch)
FACE_SIZE = 640
USAGE_FILE = config.DATA_DIR / "streetview_usage.json"
COST_PER_REQUEST = 0.007


def api_key() -> str:
    key = os.environ.get(config.GOOGLE_KEY_ENV, "").strip()
    if not key:
        raise SystemExit(f"Set {config.GOOGLE_KEY_ENV} (Street View Static API enabled) in worldwalk/.env")
    return key


class Budget:
    def __init__(self, per_run: int):
        self.per_run = per_run
        self.used_this_run = 0
        self.max_total = int(os.environ.get("WORLDWALK_GSV_MAX_TOTAL", "600"))
        self.usage = {"requests": 0, "log": []}
        if USAGE_FILE.exists():
            self.usage = json.loads(USAGE_FILE.read_text())

    def reserve(self, n: int) -> None:
        if self.used_this_run + n > self.per_run:
            raise RuntimeError(f"per-run budget of {self.per_run} billed requests reached")
        if self.usage["requests"] + n > self.max_total:
            raise RuntimeError(
                f"lifetime cap of {self.max_total} billed requests reached "
                f"(raise WORLDWALK_GSV_MAX_TOTAL to continue)"
            )
        self.used_this_run += n
        self.usage["requests"] += n

    def record(self, what: str) -> None:
        self.usage["log"].append({"t": time.time(), "what": what})
        USAGE_FILE.parent.mkdir(parents=True, exist_ok=True)
        USAGE_FILE.write_text(json.dumps(self.usage, indent=1))

    @property
    def spent_usd(self) -> float:
        return self.usage["requests"] * COST_PER_REQUEST


def lookup(lat: float, lon: float, radius_m: int = 50) -> Candidate | None:
    """Free metadata call: nearest outdoor Google panorama to (lat, lon)."""
    with http_client() as client:
        r = get_with_retry(
            client,
            META,
            params={"location": f"{lat},{lon}", "radius": radius_m, "source": "outdoor", "key": api_key()},
        )
    d = r.json()
    if d.get("status") != "OK":
        return None
    loc = d["location"]
    return Candidate(
        source="streetview",
        source_id=d["pano_id"],
        lat=loc["lat"],
        lon=loc["lng"],
        captured_at=d.get("date"),
        heading=0.0,  # faces are requested at absolute compass headings
        creator=d.get("copyright"),
        license="Google Street View (research use)",
    )


def faces_to_equirect(faces: list[np.ndarray], out_w: int = config.PANO_W) -> np.ndarray:
    out_h = out_w // 2
    xs = (np.arange(out_w) + 0.5) / out_w * 360.0 - 180.0
    ys = 90.0 - (np.arange(out_h) + 0.5) / out_h * 180.0
    yaw, pitch = np.meshgrid(np.radians(xs), np.radians(ys))
    d = np.stack([np.cos(pitch) * np.sin(yaw), np.sin(pitch), np.cos(pitch) * np.cos(yaw)], -1)
    out = np.zeros((out_h, out_w, 3), np.uint8)
    best = np.full((out_h, out_w), -np.inf)
    for (heading, pitch_deg), img in zip(FACES, faces):
        r = rot_y(heading) @ rot_x(pitch_deg)
        c = d @ r  # camera-frame rays (r.T @ d)
        z = c[..., 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            px, py = c[..., 0] / z, c[..., 1] / z
        valid = (z > 0) & (np.abs(px) <= 1.0) & (np.abs(py) <= 1.0) & (z > best)
        if not valid.any():
            continue
        s = img.shape[0]
        mx = ((px + 1) / 2 * s - 0.5).astype(np.float32)
        my = ((1 - py) / 2 * s - 0.5).astype(np.float32)
        mx[~valid] = 0
        my[~valid] = 0
        sampled = cv2.remap(img, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        out[valid] = sampled[valid]
        best[valid] = z[valid]
    return out


def make_fetcher(budget: Budget):
    key = api_key()

    def fetch(client, cand: Candidate) -> np.ndarray:
        budget.reserve(len(FACES))
        faces = []
        for heading, pitch in FACES:
            r = get_with_retry(
                client,
                STATIC,
                params={
                    "size": f"{FACE_SIZE}x{FACE_SIZE}",
                    "pano": cand.source_id,
                    "heading": heading,
                    "pitch": pitch,
                    "fov": 90,
                    "return_error_code": "true",
                    "key": key,
                },
            )
            r.raise_for_status()
            faces.append(decode_image(r.content))
        budget.record(f"pano {cand.source_id}")
        return faces_to_equirect(faces)

    return fetch
