import argparse
import hashlib
import json
import math
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import requests
from PIL import Image, ImageOps


REPO = Path(__file__).resolve().parent
API_URL = "https://graph.mapillary.com/images"
IMAGE_URL = "https://graph.mapillary.com/{image_id}"
SEARCH_FIELDS = ("id", "computed_geometry", "geometry", "sequence")
FIELDS = (
    "id",
    "computed_geometry",
    "geometry",
    "captured_at",
    "width",
    "height",
    "thumb_2048_url",
    "thumb_original_url",
    "compass_angle",
    "computed_compass_angle",
    "camera_type",
    "sequence",
)
CITIES = {
    "madison": {
        "name": "Madison, Wisconsin",
        "bbox": (-89.42, 43.055, -89.35, 43.095),
        "search_grid": 2,
    },
    "washington_dc": {
        "name": "Washington, DC",
        "bbox": (-77.06, 38.88, -76.98, 38.93),
        "search_grid": 8,
    },
    "miami": {
        "name": "Miami, Florida",
        "bbox": (-80.22, 25.75, -80.15, 25.81),
        "search_grid": 2,
    },
    "seattle": {
        "name": "Seattle, Washington",
        "bbox": (-122.37, 47.58, -122.30, 47.64),
        "search_grid": 8,
    },
    "montreal": {
        "name": "Montreal, Quebec",
        "bbox": (-73.62, 45.49, -73.54, 45.55),
        "search_grid": 8,
    },
    "denver": {
        "name": "Denver, Colorado",
        "bbox": (-105.02, 39.72, -104.96, 39.77),
        "search_grid": 4,
    },
    "new_orleans": {
        "name": "New Orleans, Louisiana",
        "bbox": (-90.10, 29.93, -90.04, 29.98),
        "search_grid": 4,
    },
    "toronto": {
        "name": "Toronto, Ontario",
        "bbox": (-79.42, 43.63, -79.34, 43.69),
        "search_grid": 8,
    },
    "barcelona": {
        "name": "Barcelona, Spain",
        "bbox": (2.13, 41.36, 2.21, 41.42),
        "search_grid": 8,
    },
    "amsterdam": {
        "name": "Amsterdam, Netherlands",
        "bbox": (4.86, 52.35, 4.94, 52.40),
        "search_grid": 8,
    },
    "mexico_city": {
        "name": "Mexico City, Mexico",
        "bbox": (-99.20, 19.38, -99.08, 19.48),
        "search_grid": 8,
    },
    "sao_paulo": {
        "name": "Sao Paulo, Brazil",
        "bbox": (-46.70, -23.60, -46.56, -23.50),
        "search_grid": 8,
    },
    "buenos_aires": {
        "name": "Buenos Aires, Argentina",
        "bbox": (-58.46, -34.65, -58.34, -34.55),
        "search_grid": 8,
    },
    "santiago": {
        "name": "Santiago, Chile",
        "bbox": (-70.72, -33.49, -70.58, -33.39),
        "search_grid": 8,
    },
    "london": {
        "name": "London, United Kingdom",
        "bbox": (-0.20, 51.47, 0.02, 51.56),
        "search_grid": 8,
    },
    "paris": {
        "name": "Paris, France",
        "bbox": (2.27, 48.82, 2.42, 48.90),
        "search_grid": 8,
    },
    "cape_town": {
        "name": "Cape Town, South Africa",
        "bbox": (18.39, -34.00, 18.52, -33.88),
        "search_grid": 8,
    },
    "nairobi": {
        "name": "Nairobi, Kenya",
        "bbox": (36.76, -1.34, 36.88, -1.23),
        "search_grid": 8,
    },
    "tokyo": {
        "name": "Tokyo, Japan",
        "bbox": (139.68, 35.63, 139.81, 35.73),
        "search_grid": 8,
    },
    "seoul": {
        "name": "Seoul, South Korea",
        "bbox": (126.91, 37.51, 127.08, 37.61),
        "search_grid": 8,
    },
    "taipei": {
        "name": "Taipei, Taiwan",
        "bbox": (121.49, 25.00, 121.60, 25.09),
        "search_grid": 8,
    },
    "bangkok": {
        "name": "Bangkok, Thailand",
        "bbox": (100.48, 13.70, 100.62, 13.82),
        "search_grid": 8,
    },
    "singapore": {
        "name": "Singapore",
        "bbox": (103.78, 1.26, 103.90, 1.38),
        "search_grid": 8,
    },
    "sydney": {
        "name": "Sydney, Australia",
        "bbox": (151.15, -33.92, 151.25, -33.82),
        "search_grid": 8,
    },
    "auckland": {
        "name": "Auckland, New Zealand",
        "bbox": (174.70, -36.91, 174.82, -36.82),
        "search_grid": 8,
    },
    "vancouver": {
        "name": "Vancouver, Canada",
        "bbox": (-123.18, 49.22, -123.05, 49.30),
        "search_grid": 8,
    },
    "san_francisco": {
        "name": "San Francisco, California",
        "bbox": (-122.52, 37.71, -122.35, 37.82),
        "search_grid": 8,
    },
    "bogota": {
        "name": "Bogota, Colombia",
        "bbox": (-74.15, 4.58, -74.03, 4.72),
        "search_grid": 8,
    },
    "lima": {
        "name": "Lima, Peru",
        "bbox": (-77.10, -12.16, -76.95, -12.02),
        "search_grid": 8,
    },
    "rio_de_janeiro": {
        "name": "Rio de Janeiro, Brazil",
        "bbox": (-43.27, -23.01, -43.15, -22.89),
        "search_grid": 8,
    },
    "lisbon": {
        "name": "Lisbon, Portugal",
        "bbox": (-9.23, 38.69, -9.09, 38.78),
        "search_grid": 8,
    },
    "berlin": {
        "name": "Berlin, Germany",
        "bbox": (13.29, 52.46, 13.52, 52.57),
        "search_grid": 8,
    },
    "rome": {
        "name": "Rome, Italy",
        "bbox": (12.40, 41.84, 12.58, 41.96),
        "search_grid": 8,
    },
    "stockholm": {
        "name": "Stockholm, Sweden",
        "bbox": (17.95, 59.28, 18.17, 59.38),
        "search_grid": 8,
    },
    "prague": {
        "name": "Prague, Czechia",
        "bbox": (14.34, 50.03, 14.53, 50.13),
        "search_grid": 8,
    },
    "istanbul": {
        "name": "Istanbul, Turkey",
        "bbox": (28.84, 40.96, 29.08, 41.10),
        "search_grid": 8,
    },
    "athens": {
        "name": "Athens, Greece",
        "bbox": (23.65, 37.93, 23.80, 38.04),
        "search_grid": 8,
    },
    "casablanca": {
        "name": "Casablanca, Morocco",
        "bbox": (-7.70, 33.52, -7.55, 33.63),
        "search_grid": 8,
    },
    "cairo": {
        "name": "Cairo, Egypt",
        "bbox": (31.17, 29.98, 31.33, 30.12),
        "search_grid": 8,
    },
    "lagos": {
        "name": "Lagos, Nigeria",
        "bbox": (3.30, 6.42, 3.48, 6.58),
        "search_grid": 8,
    },
    "dubai": {
        "name": "Dubai, United Arab Emirates",
        "bbox": (55.20, 25.12, 55.35, 25.28),
        "search_grid": 8,
    },
    "delhi": {
        "name": "Delhi, India",
        "bbox": (77.12, 28.55, 77.29, 28.72),
        "search_grid": 8,
    },
    "mumbai": {
        "name": "Mumbai, India",
        "bbox": (72.79, 18.91, 72.98, 19.17),
        "search_grid": 8,
    },
    "kuala_lumpur": {
        "name": "Kuala Lumpur, Malaysia",
        "bbox": (101.62, 3.08, 101.76, 3.20),
        "search_grid": 8,
    },
    "jakarta": {
        "name": "Jakarta, Indonesia",
        "bbox": (106.75, -6.28, 106.92, -6.10),
        "search_grid": 8,
    },
    "manila": {
        "name": "Manila, Philippines",
        "bbox": (120.94, 14.52, 121.08, 14.67),
        "search_grid": 8,
    },
    "hong_kong": {
        "name": "Hong Kong",
        "bbox": (114.10, 22.25, 114.25, 22.36),
        "search_grid": 8,
    },
    "melbourne": {
        "name": "Melbourne, Australia",
        "bbox": (144.88, -37.88, 145.05, -37.75),
        "search_grid": 8,
    },
    "perth": {
        "name": "Perth, Australia",
        "bbox": (115.78, -32.03, 115.94, -31.88),
        "search_grid": 8,
    },
    "honolulu": {
        "name": "Honolulu, Hawaii",
        "bbox": (-157.92, 21.27, -157.78, 21.36),
        "search_grid": 8,
    },
}

DEFAULT_PER_CITY = 25
DEFAULT_TOTAL = 1000


def parse_args():
    parser = argparse.ArgumentParser(
        description="Download diverse Mapillary panoramas and render perspective views."
    )
    parser.add_argument(
        "--cities",
        nargs="+",
        choices=CITIES,
        default=list(CITIES),
    )
    parser.add_argument(
        "--per-city",
        type=int,
        default=DEFAULT_PER_CITY,
        help=(
            "Target panorama total per city; existing downloads count toward "
            f"the target (default: {DEFAULT_PER_CITY})"
        ),
    )
    parser.add_argument(
        "--total",
        type=int,
        default=DEFAULT_TOTAL,
        help=f"Stop after this many panoramas across all cities (default: {DEFAULT_TOTAL})",
    )
    parser.add_argument("--candidate-limit", type=int, default=500)
    parser.add_argument("--minimum-distance-m", type=float, default=250.0)
    parser.add_argument("--view-count", type=int, default=6)
    parser.add_argument("--view-size", type=int, default=512)
    parser.add_argument("--view-fov", type=float, default=90.0)
    parser.add_argument("--view-pitch", type=float, default=0.0)
    parser.add_argument(
        "--image-quality",
        choices=("2048", "original"),
        default="2048",
        help=(
            "Mapillary rendition to download. 2048 is sufficient for retrieval; "
            "use original only when full resolution is required (default: 2048)"
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO.parent / "mapillary_data",
    )
    parser.add_argument("--token-env", default="MAPILLARY_TOKEN")
    args = parser.parse_args()

    if args.per_city < 1:
        parser.error("--per-city must be positive")
    if args.total < 1:
        parser.error("--total must be positive")
    if not 1 <= args.candidate_limit <= 2000:
        parser.error("--candidate-limit must be between 1 and 2000")
    if args.minimum_distance_m < 0:
        parser.error("--minimum-distance-m cannot be negative")
    if args.view_count < 1 or args.view_size < 1:
        parser.error("--view-count and --view-size must be positive")
    if not 1.0 <= args.view_fov < 180.0:
        parser.error("--view-fov must be between 1 and 180 degrees")
    if not -89.0 <= args.view_pitch <= 89.0:
        parser.error("--view-pitch must be between -89 and 89 degrees")
    return args


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def read_jsonl(path, key):
    records = {}
    if not path.is_file():
        return records
    with path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            record = json.loads(line)
            if key not in record:
                raise ValueError(f"{path}:{line_number} is missing {key}")
            records[str(record[key])] = record
    return records


def write_jsonl(path, records, key):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as file:
        for record in sorted(records.values(), key=lambda item: str(item[key])):
            file.write(json.dumps(record, sort_keys=True) + "\n")
    temporary.replace(path)


def geometry_coordinates(record):
    geometry = record.get("computed_geometry") or record.get("geometry") or {}
    coordinates = geometry.get("coordinates")
    if not coordinates or len(coordinates) < 2:
        return None
    return float(coordinates[0]), float(coordinates[1])


def sequence_id(record):
    sequence = record.get("sequence")
    if isinstance(sequence, dict):
        return str(sequence.get("id") or "")
    return str(sequence or "")


def haversine_meters(first, second):
    longitude_1, latitude_1 = map(math.radians, first)
    longitude_2, latitude_2 = map(math.radians, second)
    delta_longitude = longitude_2 - longitude_1
    delta_latitude = latitude_2 - latitude_1
    value = (
        math.sin(delta_latitude / 2) ** 2
        + math.cos(latitude_1)
        * math.cos(latitude_2)
        * math.sin(delta_longitude / 2) ** 2
    )
    return 6_371_000 * 2 * math.asin(min(1.0, math.sqrt(value)))


def diverse_candidate_order(candidates, bbox, initial_records, minimum_distance):
    remaining = {
        str(candidate["id"]): candidate
        for candidate in candidates
        if candidate.get("id") and geometry_coordinates(candidate)
    }
    selected_points = [
        coordinates
        for record in initial_records
        if (coordinates := geometry_coordinates(record))
    ]
    used_sequences = {
        sequence
        for record in initial_records
        if (sequence := sequence_id(record))
    }
    center = ((bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2)
    ordered = []

    while remaining:
        pool = list(remaining.values())
        unused_sequences = [
            candidate
            for candidate in pool
            if not sequence_id(candidate)
            or sequence_id(candidate) not in used_sequences
        ]
        if unused_sequences:
            pool = unused_sequences

        if selected_points:
            distance_by_id = {
                str(candidate["id"]): min(
                    haversine_meters(geometry_coordinates(candidate), point)
                    for point in selected_points
                )
                for candidate in pool
            }
            sufficiently_distant = [
                candidate
                for candidate in pool
                if distance_by_id[str(candidate["id"])] >= minimum_distance
            ]
            if sufficiently_distant:
                pool = sufficiently_distant
            choice = max(
                pool,
                key=lambda candidate: distance_by_id[str(candidate["id"])],
            )
        else:
            choice = min(
                pool,
                key=lambda candidate: haversine_meters(
                    geometry_coordinates(candidate), center
                ),
            )

        ordered.append(choice)
        remaining.pop(str(choice["id"]))
        selected_points.append(geometry_coordinates(choice))
        if sequence := sequence_id(choice):
            used_sequences.add(sequence)

    return ordered


def request_json(session, url, params, timeout=60, attempts=3):
    for attempt in range(attempts):
        try:
            response = session.get(url, params=params, timeout=timeout)
        except (requests.ConnectionError, requests.Timeout):
            if attempt + 1 == attempts:
                raise
            time.sleep(2**attempt)
            continue

        if response.status_code not in {429, 500, 502, 503, 504}:
            response.raise_for_status()
            return response.json()
        if attempt + 1 == attempts:
            response.raise_for_status()

        retry_after = response.headers.get("Retry-After")
        delay = float(retry_after) if retry_after else 2**attempt
        time.sleep(min(delay, 10))

    raise RuntimeError("Mapillary request exhausted all attempts")


def split_bbox(bbox, columns=2, rows=2):
    west, south, east, north = bbox
    longitude_step = (east - west) / columns
    latitude_step = (north - south) / rows
    return [
        (
            west + column * longitude_step,
            south + row * latitude_step,
            west + (column + 1) * longitude_step,
            south + (row + 1) * latitude_step,
        )
        for row in range(rows)
        for column in range(columns)
    ]


def geographically_spread_tiles(bbox, grid_size):
    tiles = split_bbox(bbox, columns=grid_size, rows=grid_size)
    centers = [
        ((tile[0] + tile[2]) / 2, (tile[1] + tile[3]) / 2)
        for tile in tiles
    ]
    city_center = ((bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2)
    remaining = set(range(len(tiles)))
    first = min(
        remaining,
        key=lambda index: haversine_meters(centers[index], city_center),
    )
    order = [first]
    remaining.remove(first)
    while remaining:
        next_index = max(
            remaining,
            key=lambda index: min(
                haversine_meters(centers[index], centers[selected])
                for selected in order
            ),
        )
        order.append(next_index)
        remaining.remove(next_index)
    return [(index + 1, tiles[index]) for index in order]


def query_candidates(
    session,
    bbox,
    limit,
    grid_size,
    max_tiles=12,
    desired_candidates=30,
):
    tiles = geographically_spread_tiles(bbox, grid_size)[:max_tiles]
    per_tile_limit = min(
        100,
        max(20, math.ceil(limit / (grid_size * grid_size))),
    )
    candidates = {}
    failed_tiles = 0
    for attempt_number, (tile_number, tile) in enumerate(tiles, start=1):
        try:
            payload = request_json(
                session,
                API_URL,
                params={
                    "bbox": ",".join(str(value) for value in tile),
                    "is_pano": "true",
                    "limit": per_tile_limit,
                    "fields": ",".join(SEARCH_FIELDS),
                },
                attempts=1,
            )
        except requests.RequestException as error:
            failed_tiles += 1
            status = error.response.status_code if error.response is not None else "network"
            print(
                f"  Search attempt {attempt_number}/{len(tiles)} "
                f"(grid tile {tile_number}/{grid_size * grid_size}) "
                f"failed ({status}); continuing"
            )
            continue

        for candidate in payload.get("data", []):
            if candidate.get("id"):
                candidates[str(candidate["id"])] = candidate
        print(
            f"  Search attempt {attempt_number}/{len(tiles)} "
            f"(grid tile {tile_number}/{grid_size * grid_size}) "
            f"returned {len(payload.get('data', []))} panoramas"
        )
        if len(candidates) >= desired_candidates:
            break

    if not candidates:
        print(
            f"  No candidates returned across {len(tiles)} attempted search tiles "
            f"({failed_tiles} failed); skipping this city"
        )
        return []
    return list(candidates.values())[:limit]


def query_image_details(session, image_id):
    return request_json(
        session,
        IMAGE_URL.format(image_id=image_id),
        params={"fields": ",".join(FIELDS)},
    )


def download_image(session, record, destination, image_quality):
    if image_quality == "original":
        source_fields = ("thumb_original_url", "thumb_2048_url")
    else:
        source_fields = ("thumb_2048_url", "thumb_original_url")
    source_field = next(
        (field for field in source_fields if record.get(field)),
        None,
    )
    image_url = record.get(source_field) if source_field else None
    if not image_url:
        raise ValueError("Mapillary returned no downloadable image URL")

    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".part")
    digest = hashlib.sha256()
    with session.get(image_url, timeout=(15, 180), stream=True) as response:
        response.raise_for_status()
        with temporary.open("wb") as file:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    file.write(chunk)
                    digest.update(chunk)
    temporary.replace(destination)
    return digest.hexdigest(), source_field


def projection_map(yaw_degrees, pitch_degrees, fov_degrees, size):
    tangent = math.tan(math.radians(fov_degrees) / 2)
    horizontal = ((np.arange(size, dtype=np.float32) + 0.5) / size * 2 - 1) * tangent
    vertical = (1 - (np.arange(size, dtype=np.float32) + 0.5) / size * 2) * tangent
    ray_x, ray_y = np.meshgrid(horizontal, vertical)
    ray_z = np.ones_like(ray_x)
    norm = np.sqrt(ray_x**2 + ray_y**2 + ray_z**2)
    ray_x, ray_y, ray_z = ray_x / norm, ray_y / norm, ray_z / norm

    pitch = math.radians(pitch_degrees)
    pitched_y = ray_y * math.cos(pitch) + ray_z * math.sin(pitch)
    pitched_z = -ray_y * math.sin(pitch) + ray_z * math.cos(pitch)

    yaw = math.radians(yaw_degrees)
    world_x = ray_x * math.cos(yaw) + pitched_z * math.sin(yaw)
    world_z = -ray_x * math.sin(yaw) + pitched_z * math.cos(yaw)
    longitude = np.arctan2(world_x, world_z)
    latitude = np.arcsin(np.clip(pitched_y, -1.0, 1.0))
    return longitude, latitude


def bilinear_sample(panorama, longitude, latitude):
    height, width = panorama.shape[:2]
    source_x = (longitude / (2 * math.pi) + 0.5) * width
    source_y = (0.5 - latitude / math.pi) * height

    x0 = np.floor(source_x).astype(np.int32) % width
    x1 = (x0 + 1) % width
    y0 = np.clip(np.floor(source_y).astype(np.int32), 0, height - 1)
    y1 = np.clip(y0 + 1, 0, height - 1)
    weight_x = (source_x - np.floor(source_x))[..., None]
    weight_y = (source_y - np.floor(source_y))[..., None]

    top = panorama[y0, x0] * (1 - weight_x) + panorama[y0, x1] * weight_x
    bottom = panorama[y1, x0] * (1 - weight_x) + panorama[y1, x1] * weight_x
    return np.clip(top * (1 - weight_y) + bottom * weight_y, 0, 255).astype(np.uint8)


def render_views(
    panorama_path,
    panorama_id,
    collection_dir,
    view_count,
    view_size,
    view_fov,
    view_pitch,
):
    with Image.open(panorama_path) as source:
        panorama_image = ImageOps.exif_transpose(source).convert("RGB")
    width, height = panorama_image.size
    if not 1.75 <= width / height <= 2.25:
        raise ValueError(
            f"expected an equirectangular image near 2:1, received {width}x{height}"
        )

    panorama = np.asarray(panorama_image, dtype=np.float32)
    records = []
    views_dir = panorama_path.parent / "rendered_views"
    views_dir.mkdir(parents=True, exist_ok=True)
    for index in range(view_count):
        yaw = index * 360.0 / view_count
        view_id = f"{panorama_id}_yaw_{round(yaw):03d}"
        view_path = views_dir / (
            f"yaw_{round(yaw):03d}_pitch_{round(view_pitch):+03d}"
            f"_fov_{round(view_fov):03d}.jpg"
        )
        if not view_path.is_file():
            longitude, latitude = projection_map(
                yaw, view_pitch, view_fov, view_size
            )
            rendered = bilinear_sample(panorama, longitude, latitude)
            Image.fromarray(rendered, mode="RGB").save(
                view_path, quality=90, subsampling=0
            )

        records.append(
            {
                "view_id": view_id,
                "panorama_id": panorama_id,
                "kind": "rendered",
                "path": view_path.relative_to(collection_dir).as_posix(),
                "yaw": yaw,
                "pitch": view_pitch,
                "fov": view_fov,
                "width": view_size,
                "height": view_size,
            }
        )
    return records, (width, height)


def panorama_record(candidate, city_slug, collection_dir, panorama_path):
    coordinates = geometry_coordinates(candidate)
    return {
        "id": str(candidate["id"]),
        "collection": city_slug,
        "panorama_path": panorama_path.relative_to(collection_dir).as_posix(),
        "longitude": coordinates[0] if coordinates else None,
        "latitude": coordinates[1] if coordinates else None,
        "captured_at": candidate.get("captured_at"),
        "compass_angle": candidate.get("compass_angle"),
        "computed_compass_angle": candidate.get("computed_compass_angle"),
        "camera_type": candidate.get("camera_type"),
        "sequence_id": sequence_id(candidate) or None,
        "api_width": candidate.get("width"),
        "api_height": candidate.get("height"),
        "computed_geometry": candidate.get("computed_geometry"),
        "geometry": candidate.get("geometry"),
    }


def persist_metadata(panorama_path, view_path, panoramas, views):
    write_jsonl(panorama_path, panoramas, "id")
    write_jsonl(view_path, views, "view_id")


def completed_collection_ids(collection_dir, required_view_count):
    panoramas = read_jsonl(
        collection_dir / "metadata" / "panoramas.jsonl",
        "id",
    )
    views = read_jsonl(
        collection_dir / "metadata" / "views.jsonl",
        "view_id",
    )
    valid_view_counts = {}
    for view in views.values():
        panorama_id = str(view.get("panorama_id", ""))
        relative_path = view.get("path")
        if (
            panorama_id
            and relative_path
            and (collection_dir / relative_path).is_file()
        ):
            valid_view_counts[panorama_id] = (
                valid_view_counts.get(panorama_id, 0) + 1
            )

    completed = set()
    for panorama_id, record in panoramas.items():
        relative_path = record.get("panorama_path")
        if (
            relative_path
            and (collection_dir / relative_path).is_file()
            and valid_view_counts.get(panorama_id, 0) >= required_view_count
        ):
            completed.add(panorama_id)
    return completed


def process_city(session, city_slug, config, args, target_count):
    collection_dir = args.output.resolve() / city_slug
    panorama_metadata_path = collection_dir / "metadata" / "panoramas.jsonl"
    view_metadata_path = collection_dir / "metadata" / "views.jsonl"
    panoramas = read_jsonl(panorama_metadata_path, "id")
    views = read_jsonl(view_metadata_path, "view_id")

    write_json(
        collection_dir / "collection.json",
        {
            "slug": city_slug,
            "name": config["name"],
            "bbox": config["bbox"],
            "source": "Mapillary",
            "is_pano": True,
            "target_panorama_count": target_count,
            "download_quality": args.image_quality,
            "selection": {
                "strategy": "different sequences followed by geographic farthest-point sampling",
                "minimum_distance_m": args.minimum_distance_m,
                "search_grid": config["search_grid"],
                "maximum_search_tiles": 12,
            },
            "rendered_views": {
                "count": args.view_count,
                "size": [args.view_size, args.view_size],
                "fov": args.view_fov,
                "pitch": args.view_pitch,
            },
            "last_updated_at": utc_now(),
        },
    )

    completed_ids = []
    for panorama_id, record in sorted(panoramas.items()):
        panorama_path = collection_dir / record["panorama_path"]
        if not panorama_path.is_file():
            continue
        try:
            view_records, dimensions = render_views(
                panorama_path,
                panorama_id,
                collection_dir,
                args.view_count,
                args.view_size,
                args.view_fov,
                args.view_pitch,
            )
        except Exception as error:
            print(f"  Existing {panorama_id} cannot be rendered: {error}")
            continue
        record["downloaded_width"], record["downloaded_height"] = dimensions
        for view_record in view_records:
            views[view_record["view_id"]] = view_record
        completed_ids.append(panorama_id)
        if len(completed_ids) == target_count:
            break

    if len(completed_ids) < target_count:
        candidates = query_candidates(
            session,
            config["bbox"],
            args.candidate_limit,
            config["search_grid"],
            max_tiles=12,
            desired_candidates=max(30, target_count * 3),
        )
        candidates = [
            candidate
            for candidate in candidates
            if str(candidate.get("id", "")) not in completed_ids
            and geometry_coordinates(candidate)
        ]
        initial_records = [panoramas[panorama_id] for panorama_id in completed_ids]
        candidates = diverse_candidate_order(
            candidates,
            config["bbox"],
            initial_records,
            args.minimum_distance_m,
        )
        print(f"  API candidates: {len(candidates)}")

        for candidate_summary in candidates:
            if len(completed_ids) >= target_count:
                break
            panorama_id = str(candidate_summary["id"])
            try:
                candidate = query_image_details(session, panorama_id)
            except requests.RequestException as error:
                status = (
                    error.response.status_code
                    if error.response is not None
                    else "network"
                )
                print(f"  Skipped {panorama_id}: metadata request failed ({status})")
                continue

            for key in ("computed_geometry", "geometry", "sequence"):
                if not candidate.get(key) and candidate_summary.get(key):
                    candidate[key] = candidate_summary[key]
            if not (
                candidate.get("thumb_original_url")
                or candidate.get("thumb_2048_url")
            ):
                print(f"  Skipped {panorama_id}: no downloadable image URL")
                continue

            panorama_dir = collection_dir / "panoramas" / panorama_id
            panorama_path = panorama_dir / "panorama.jpg"
            record = panorama_record(
                candidate, city_slug, collection_dir, panorama_path
            )

            try:
                if not panorama_path.is_file():
                    checksum, source_field = download_image(
                        session,
                        candidate,
                        panorama_path,
                        args.image_quality,
                    )
                    record["sha256"] = checksum
                    record["download_source"] = source_field
                    record["downloaded_at"] = utc_now()
                elif panorama_id in panoramas:
                    record.update(
                        {
                            key: value
                            for key, value in panoramas[panorama_id].items()
                            if key
                            in {
                                "sha256",
                                "download_source",
                                "downloaded_at",
                            }
                        }
                    )

                view_records, dimensions = render_views(
                    panorama_path,
                    panorama_id,
                    collection_dir,
                    args.view_count,
                    args.view_size,
                    args.view_fov,
                    args.view_pitch,
                )
                record["downloaded_width"], record["downloaded_height"] = dimensions
            except Exception as error:
                record["error"] = str(error)
                panoramas[panorama_id] = record
                persist_metadata(
                    panorama_metadata_path,
                    view_metadata_path,
                    panoramas,
                    views,
                )
                print(f"  Skipped {panorama_id}: {error}")
                continue

            record.pop("error", None)
            panoramas[panorama_id] = record
            for view_record in view_records:
                views[view_record["view_id"]] = view_record
            completed_ids.append(panorama_id)
            persist_metadata(
                panorama_metadata_path,
                view_metadata_path,
                panoramas,
                views,
            )
            print(
                f"  [{len(completed_ids)}/{target_count}] {panorama_id} "
                f"at ({record['latitude']:.5f}, {record['longitude']:.5f})"
            )

    persist_metadata(
        panorama_metadata_path,
        view_metadata_path,
        panoramas,
        views,
    )
    print(f"  Complete panoramas: {len(completed_ids)}/{target_count}")
    return len(completed_ids)


def main():
    args = parse_args()
    token = os.environ.get(args.token_env)
    if not token:
        raise SystemExit(
            f"Set the {args.token_env} environment variable to a Mapillary access token."
        )

    session = requests.Session()
    session.headers.update({"Authorization": f"OAuth {token}"})
    data_root = args.output.resolve()
    existing_counts = {
        city_slug: len(
            completed_collection_ids(
                data_root / city_slug,
                args.view_count,
            )
        )
        for city_slug in args.cities
    }
    total = sum(existing_counts.values())
    print(
        f"Found {total} existing complete panoramas across "
        f"{len(args.cities)} configured cities."
    )

    results = {}
    targets = {}
    for city_slug in args.cities:
        if total >= args.total:
            print(f"\nReached global target of {args.total} panoramas; stopping.")
            break
        existing_count = existing_counts[city_slug]
        if existing_count >= args.per_city:
            continue
        target_count = min(
            args.per_city,
            existing_count + args.total - total,
        )
        targets[city_slug] = target_count
        print(f"\n{CITIES[city_slug]['name']}")
        try:
            results[city_slug] = process_city(
                session,
                city_slug,
                CITIES[city_slug],
                args,
                target_count,
            )
        except Exception as error:
            results[city_slug] = existing_count
            print(f"  City skipped after error: {error}")
        total += max(0, results[city_slug] - existing_count)
        print(f"  Global progress: {total}/{args.total} panoramas")

    print("\nCollection summary")
    for city_slug, completed in results.items():
        target_count = targets[city_slug]
        status = "complete" if completed >= target_count else "partial or skipped"
        print(
            f"  {CITIES[city_slug]['name']}: "
            f"{completed}/{target_count} panoramas ({status})"
        )
    print(f"  Total: {total}/{args.total} panoramas")


if __name__ == "__main__":
    main()
