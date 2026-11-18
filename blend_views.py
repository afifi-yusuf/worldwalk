import argparse
import csv
import re
from pathlib import Path

from PIL import Image, ImageOps


REPO = Path(__file__).resolve().parent
CAMERA_COLUMNS = {
    "front": "CAM_FRONT",
    "back": "CAM_BACK",
    "left": "CAM_LEFT",
    "right": "CAM_RIGHT",
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Create a spatial alpha transition between two directional views."
    )
    parser.add_argument("--from-id", required=True, help="Starting panorama ID")
    parser.add_argument("--from-camera", required=True, choices=CAMERA_COLUMNS)
    parser.add_argument("--to-id", required=True, help="Destination panorama ID")
    parser.add_argument("--to-camera", required=True, choices=CAMERA_COLUMNS)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=REPO.parent / "panorama_subset" / "manifest.csv",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO / "blend_output",
    )
    parser.add_argument(
        "--direction",
        choices=("left-to-right", "right-to-left"),
        default="left-to-right",
        help="Direction from the source view toward the destination view",
    )
    parser.add_argument(
        "--blend-width",
        type=float,
        default=0.35,
        help="Fraction of image width used for the blended band (default: 0.35)",
    )
    parser.add_argument(
        "--center",
        type=float,
        default=0.5,
        help="Horizontal center of the blended band from 0.0 to 1.0 (default: 0.5)",
    )
    parser.add_argument(
        "--width",
        type=int,
        help="Optional output width; the source image width is used by default",
    )
    args = parser.parse_args()

    if args.width is not None and args.width < 1:
        parser.error("--width must be positive")
    if not 0.0 < args.blend_width <= 1.0:
        parser.error("--blend-width must be greater than 0.0 and at most 1.0")
    if not 0.0 <= args.center <= 1.0:
        parser.error("--center must be between 0.0 and 1.0")
    return args


def find_view(manifest, panorama_id, camera):
    column = CAMERA_COLUMNS[camera]
    with manifest.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        required = {"panorama_id", column}
        missing = required.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Missing manifest columns: {', '.join(sorted(missing))}")

        matches = [row for row in reader if row["panorama_id"] == panorama_id]

    if not matches:
        raise ValueError(f"Panorama ID is absent from the manifest: {panorama_id}")
    if len(matches) > 1:
        raise ValueError(f"Panorama ID appears more than once: {panorama_id}")

    path = manifest.parent / matches[0][column]
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def load_rgb(path):
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def prepare_images(from_path, to_path, width):
    first = load_rgb(from_path)
    second = load_rgb(to_path)

    output_width = first.width if width is None else min(width, first.width)
    output_height = round(output_width * first.height / first.width)
    size = (output_width, output_height)

    first = ImageOps.fit(first, size, method=Image.Resampling.LANCZOS)
    second = ImageOps.fit(second, size, method=Image.Resampling.LANCZOS)
    return first, second


def safe_name(value):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("._-") or "view"


def horizontal_mask(size, direction, blend_width, center):
    width, height = size
    band_width = max(1.0, width * blend_width)
    band_start = width * center - band_width / 2
    mask_values = []
    for x in range(width):
        destination_weight = min(1.0, max(0.0, (x - band_start) / band_width))
        if direction == "right-to-left":
            destination_weight = 1.0 - destination_weight
        mask_values.append(round(destination_weight * 255))

    mask = Image.new("L", (width, 1))
    mask.putdata(mask_values)
    return mask.resize((width, height))


def write_blend(first, second, output, direction, blend_width, center):
    mask = horizontal_mask(first.size, direction, blend_width, center)
    output.parent.mkdir(parents=True, exist_ok=True)
    Image.composite(second, first, mask).save(output)


def main():
    args = parse_args()
    manifest = args.manifest.resolve()
    from_path = find_view(manifest, args.from_id, args.from_camera)
    to_path = find_view(manifest, args.to_id, args.to_camera)
    first, second = prepare_images(from_path, to_path, args.width)

    filename = (
        f"{safe_name(args.from_id)}-{args.from_camera}__to__"
        f"{safe_name(args.to_id)}-{args.to_camera}__{args.direction}.png"
    )
    output = args.output_dir.resolve() / filename
    write_blend(
        first,
        second,
        output,
        args.direction,
        args.blend_width,
        args.center,
    )

    print(f"From: {from_path}")
    print(f"To:   {to_path}")
    print(f"Direction: {args.direction}")
    print(f"Blend width: {args.blend_width:.2f}")
    print(f"Blend: {output}")


if __name__ == "__main__":
    main()
