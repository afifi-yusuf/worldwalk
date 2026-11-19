"""Named places to collect panoramas from.

Radii are deliberately small (a few km around the centre) so a modest download
budget still covers the recognisable part of each place. Pass ``--bbox`` to any
fetch command to override.
"""

from __future__ import annotations

import math

# name -> (country, lat, lon, radius_km, tags)
PLACES: dict[str, tuple[str, float, float, float, tuple[str, ...]]] = {
    # North America
    "San Francisco": ("US", 37.7790, -122.4194, 5, ("city", "hills", "coast")),
    "Berkeley": ("US", 37.8715, -122.2730, 3, ("city", "campus")),
    "Los Angeles": ("US", 34.0522, -118.2437, 8, ("city", "sprawl")),
    "Las Vegas": ("US", 36.1147, -115.1728, 6, ("city", "desert")),
    "Phoenix": ("US", 33.4484, -112.0740, 8, ("city", "desert")),
    "Death Valley": ("US", 36.4617, -116.8670, 25, ("desert", "nature")),
    "Joshua Tree": ("US", 34.1347, -116.3131, 15, ("desert", "nature")),
    "New York": ("US", 40.7580, -73.9855, 4, ("city", "dense")),
    "Chicago": ("US", 41.8819, -87.6278, 4, ("city", "dense")),
    "Seattle": ("US", 47.6062, -122.3321, 4, ("city", "coast")),
    "Mexico City": ("MX", 19.4326, -99.1332, 6, ("city",)),
    # South America
    "Rio de Janeiro": ("BR", -22.9519, -43.2105, 7, ("city", "coast", "hills")),
    "Buenos Aires": ("AR", -34.6037, -58.3816, 6, ("city",)),
    "Cusco": ("PE", -13.5320, -71.9675, 4, ("city", "mountains")),
    # Europe
    "London": ("GB", 51.5074, -0.1278, 5, ("city", "dense")),
    "Paris": ("FR", 48.8566, 2.3522, 4, ("city", "dense")),
    "Lyon": ("FR", 45.7640, 4.8357, 4, ("city",)),
    "Marseille": ("FR", 43.2965, 5.3698, 5, ("city", "coast")),
    "Nice": ("FR", 43.7034, 7.2663, 4, ("city", "coast")),
    "Chamonix": ("FR", 45.9237, 6.8694, 6, ("mountains", "snow", "village")),
    "Brittany Coast": ("FR", 48.3600, -4.7700, 12, ("coast", "rural")),
    "Bordeaux": ("FR", 44.8378, -0.5792, 4, ("city",)),
    "Strasbourg": ("FR", 48.5734, 7.7521, 3, ("city",)),
    "Berlin": ("DE", 52.5200, 13.4050, 5, ("city",)),
    "Brussels": ("BE", 50.8467, 4.3525, 3, ("city",)),
    "Amsterdam": ("NL", 52.3676, 4.9041, 3, ("city", "canals")),
    "Barcelona": ("ES", 41.3874, 2.1686, 4, ("city", "coast")),
    "Rome": ("IT", 41.9028, 12.4964, 4, ("city", "historic")),
    "Stockholm": ("SE", 59.3293, 18.0686, 4, ("city", "water")),
    "Reykjavik": ("IS", 64.1466, -21.9426, 4, ("city", "coast")),
    "Istanbul": ("TR", 41.0082, 28.9784, 5, ("city",)),
    # Africa & Middle East
    "Cairo": ("EG", 30.0444, 31.2357, 6, ("city", "desert")),
    "Marrakech": ("MA", 31.6295, -7.9811, 4, ("city", "desert")),
    "Merzouga": ("MA", 31.0802, -4.0133, 15, ("desert", "nature")),
    "Cape Town": ("ZA", -33.9249, 18.4241, 5, ("city", "coast", "mountains")),
    "Nairobi": ("KE", -1.2921, 36.8219, 6, ("city",)),
    "Dubai": ("AE", 25.1972, 55.2744, 8, ("city", "desert")),
    # Asia & Oceania
    "Mumbai": ("IN", 19.0760, 72.8777, 6, ("city", "dense")),
    "Bangkok": ("TH", 13.7563, 100.5018, 6, ("city",)),
    "Singapore": ("SG", 1.2903, 103.8520, 5, ("city", "tropical")),
    "Hong Kong": ("HK", 22.2988, 114.1722, 4, ("city", "dense")),
    "Tokyo": ("JP", 35.6812, 139.7671, 6, ("city", "dense")),
    "Kyoto": ("JP", 35.0116, 135.7681, 4, ("city", "historic")),
    "Seoul": ("KR", 37.5665, 126.9780, 6, ("city",)),
    "Sydney": ("AU", -33.8688, 151.2093, 5, ("city", "coast")),
    "Melbourne": ("AU", -37.8136, 144.9631, 5, ("city",)),
    "Auckland": ("NZ", -36.8485, 174.7633, 5, ("city", "coast")),
}


def lookup(name: str) -> tuple[str, tuple[float, float, float, float]]:
    """Resolve a place name (case-insensitive) to (canonical name, bbox)."""
    for key, (_, lat, lon, radius, _) in PLACES.items():
        if key.lower() == name.lower():
            return key, bbox_around(lat, lon, radius)
    raise KeyError(f"Unknown place {name!r}. Known: {', '.join(sorted(PLACES))}. Use --bbox instead.")


def country_of(name: str) -> str | None:
    entry = PLACES.get(name)
    return entry[0] if entry else None


def bbox_around(lat: float, lon: float, radius_km: float) -> tuple[float, float, float, float]:
    """(min_lon, min_lat, max_lon, max_lat) covering a square of +-radius_km."""
    dlat = radius_km / 111.32
    dlon = radius_km / (111.32 * max(0.05, math.cos(math.radians(lat))))
    return (lon - dlon, lat - dlat, lon + dlon, lat + dlat)


def parse_bbox(text: str) -> tuple[float, float, float, float]:
    parts = [float(x) for x in text.split(",")]
    if len(parts) != 4:
        raise ValueError("bbox must be min_lon,min_lat,max_lon,max_lat")
    return tuple(parts)  # type: ignore[return-value]


def grid_cells(bbox, cell_deg: float) -> list[tuple[float, float, float, float]]:
    min_lon, min_lat, max_lon, max_lat = bbox
    cells = []
    nx = max(1, math.ceil((max_lon - min_lon) / cell_deg))
    ny = max(1, math.ceil((max_lat - min_lat) / cell_deg))
    for i in range(nx):
        for j in range(ny):
            x0 = min_lon + i * (max_lon - min_lon) / nx
            x1 = min_lon + (i + 1) * (max_lon - min_lon) / nx
            y0 = min_lat + j * (max_lat - min_lat) / ny
            y1 = min_lat + (j + 1) * (max_lat - min_lat) / ny
            cells.append((x0, y0, x1, y1))
    return cells
