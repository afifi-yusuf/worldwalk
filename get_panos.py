import os
import requests
from pathlib import Path


url = "https://graph.mapillary.com/images"

params = {
    "bbox": "-122.270,37.865,-122.260,37.875",
    "is_pano": "true",
    "limit": 100,
    "fields": (
        "id,computed_geometry,captured_at,"
        "width,height,thumb_2048_url,"
        "thumb_original_url,compass_angle"
    ),
}

response = requests.get(
    url,
    params=params,
    headers={
        "Authorization": f"OAuth {os.environ['MAPILLARY_TOKEN']}"
    },
    timeout=30,
)

response.raise_for_status()

images = response.json().get("data", [])

print(f"Found {len(images)} panoramas")


output_dir = Path("downloaded_panos/")
output_dir.mkdir(parents=True, exist_ok=True)

for img in images[:10]:
    image_url = img.get("thumb_original_url")

    if not image_url:
        continue

    r = requests.get(image_url, timeout=120)
    r.raise_for_status()

    (output_dir / f"{img['id']}.jpg").write_bytes(r.content)