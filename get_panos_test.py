import argparse
import os
from time import perf_counter

import requests

from get_panos import API_URL, CITIES, split_bbox


DEFAULT_CITIES = ("washington_dc", "seattle", "montreal")


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Probe Mapillary panorama searches at progressively smaller bbox sizes. "
            "This diagnostic downloads no images."
        )
    )
    parser.add_argument(
        "--cities",
        nargs="+",
        choices=CITIES,
        default=list(DEFAULT_CITIES),
    )
    parser.add_argument(
        "--grid-sizes",
        nargs="+",
        type=int,
        default=(1, 2, 4, 8),
        help="Split each city bbox into N by N tiles",
    )
    parser.add_argument("--limit", type=int, default=5)
    parser.add_argument("--token-env", default="MAPILLARY_TOKEN")
    args = parser.parse_args()
    if any(size < 1 for size in args.grid_sizes):
        parser.error("--grid-sizes values must be positive")
    if not 1 <= args.limit <= 100:
        parser.error("--limit must be between 1 and 100")
    return args


def representative_tiles(bbox, grid_size):
    tiles = split_bbox(bbox, columns=grid_size, rows=grid_size)
    if len(tiles) <= 3:
        return list(enumerate(tiles, start=1))

    indices = sorted({0, len(tiles) // 2, len(tiles) - 1})
    return [(index + 1, tiles[index]) for index in indices]


def query_tile(session, bbox, limit):
    start = perf_counter()
    try:
        response = session.get(
            API_URL,
            params={
                "bbox": ",".join(str(value) for value in bbox),
                "is_pano": "true",
                "limit": limit,
                "fields": "id,computed_geometry",
            },
            timeout=60,
        )
    except (requests.ConnectionError, requests.Timeout) as error:
        return {
            "ok": False,
            "status": type(error).__name__,
            "count": 0,
            "seconds": perf_counter() - start,
        }

    elapsed = perf_counter() - start
    if not response.ok:
        return {
            "ok": False,
            "status": response.status_code,
            "count": 0,
            "seconds": elapsed,
        }

    return {
        "ok": True,
        "status": response.status_code,
        "count": len(response.json().get("data", [])),
        "seconds": elapsed,
    }


def format_bbox(bbox):
    west, south, east, north = bbox
    return f"{west:.6f},{south:.6f},{east:.6f},{north:.6f}"


def main():
    args = parse_args()
    token = os.environ.get(args.token_env)
    if not token:
        raise SystemExit(
            f"Set and export {args.token_env} before running this diagnostic."
        )

    session = requests.Session()
    session.headers.update({"Authorization": f"OAuth {token}"})

    total_requests = 0
    for city_slug in args.cities:
        city = CITIES[city_slug]
        print(f"\n{city['name']}")
        city_successes = []
        for grid_size in args.grid_sizes:
            probes = representative_tiles(city["bbox"], grid_size)
            successful = 0
            print(
                f"  {grid_size}x{grid_size} grid "
                f"({len(probes)} representative probe{'s' if len(probes) != 1 else ''})"
            )
            for tile_number, bbox in probes:
                result = query_tile(session, bbox, args.limit)
                total_requests += 1
                successful += int(result["ok"])
                marker = "OK" if result["ok"] else "FAIL"
                print(
                    f"    {marker} tile {tile_number}/{grid_size * grid_size} "
                    f"status={result['status']} results={result['count']} "
                    f"time={result['seconds']:.1f}s bbox={format_bbox(bbox)}"
                )
            city_successes.append((grid_size, successful, len(probes)))

        working = [
            grid_size
            for grid_size, successful, _ in city_successes
            if successful > 0
        ]
        if working:
            print(f"  Smallest working subdivision in this test: {min(working)}x{min(working)}")
        else:
            print("  No tested subdivision returned a successful representative probe")

    print(f"\nDiagnostic complete. Requests made: {total_requests}")
    print("No panorama images or metadata were written.")


if __name__ == "__main__":
    main()
