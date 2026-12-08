"""PaintCheck pipeline - step 1: cut road chips out of a satellite image.

Usage:
    python road_chip.py <satellite_image> [output_dir] [conf] [--min-road X] [--stride N=128] [--overlay]

Runs a YOLOv8 road-segmentation model over the image, then slices the
detected road area into small 256x256 "chips" and saves every chip that
contains enough road pixels, printing each chip's path to stdout so
later pipeline steps can consume them.
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
from huggingface_hub import hf_hub_download
from ultralytics import YOLO

# YOLOv8-seg model trained on aerial imagery (MIT license).
# Checkpoint classes: {0: car, 1: forest, 2: road} -- we keep only "road".
MODEL_REPO = "pemix09/satellite-images-segmentation"
WEIGHTS_FILE = "runs/segment/train-road-car/weights/best.pt"
DEFAULT_CONF = 0.1
CHIP_SIZE = 256  # px, side of each chip
DEFAULT_MIN_ROAD = 0.10  # keep a chip if >=10% of its pixels are road
MIN_ELONG = 3.0  # bbox length/width a road must have
MAX_FILL = 0.40  # max bbox solid fraction for compact shapes
JUNK_AREA_FRAC = 0.25   # blob must cover >=25% of chip to count as junk-dominant
JUNK_ELONG = 2.2        # compact: bbox length/width below this
JUNK_FILL = 0.55        # solid: bbox fill above this (roundabout rings ~0.45 survive)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog=Path(sys.argv[0]).name,
        description="Cut 256x256 road chips out of a satellite image.",
    )
    parser.add_argument("image", help="satellite image to chip")
    parser.add_argument("output_dir", nargs="?", default="chips", help="directory for chips (default: chips)")
    parser.add_argument("conf", nargs="?", type=float, default=DEFAULT_CONF, help=f"detection confidence (default: {DEFAULT_CONF})")
    parser.add_argument("--min-road", type=float, default=DEFAULT_MIN_ROAD, help=f"min road fraction to keep a chip (default: {DEFAULT_MIN_ROAD})")
    parser.add_argument("--stride", type=int, default=128, help="tile origin stride in px, 1-256 (default: 128)")
    parser.add_argument("--overlay", action="store_true", help="also write an overlay image with the road mask and kept tiles")
    return parser.parse_args()


def tile_origins(size: int, stride: int) -> list[int]:
    """Origins at `stride` spacing, plus an edge-aligned tile if needed."""
    starts = list(range(0, size - CHIP_SIZE + 1, stride))
    if starts[-1] != size - CHIP_SIZE:
        starts.append(size - CHIP_SIZE)
    return starts


def filter_road_blobs(mask):
    """Drop mask components that are compact AND solid (not road-shaped)."""
    num, labels, stats, _ = cv2.connectedComponentsWithStats((mask > 0).astype("uint8"), connectivity=8)
    clean = np.zeros_like(mask)
    dropped = 0
    for i in range(1, num):
        x, y, w, h, area = stats[i]
        elong = max(w, h) / max(1, min(w, h))
        fill = area / float(w * h)
        if elong >= MIN_ELONG or fill <= MAX_FILL:
            clean[labels == i] = 255
        else:
            dropped += 1
    return clean, dropped


def chip_is_road_shaped(patch):
    """False if the chip's largest road blob is fat, compact AND solid (junk)."""
    num, labels, stats, _ = cv2.connectedComponentsWithStats((patch > 0).astype("uint8"), connectivity=8)
    if num <= 1:
        return False
    i = 1 + int(stats[1:, cv2.CC_STAT_AREA].argmax())
    w, h, area = int(stats[i, cv2.CC_STAT_WIDTH]), int(stats[i, cv2.CC_STAT_HEIGHT]), int(stats[i, cv2.CC_STAT_AREA])
    if area < JUNK_AREA_FRAC * CHIP_SIZE * CHIP_SIZE:
        return True  # road is thin/partial relative to chip — fine
    elong = max(w, h) / max(1, min(w, h))
    fill = area / float(w * h)
    return not (elong < JUNK_ELONG and fill > JUNK_FILL)


def main() -> None:
    args = parse_args()

    if args.stride < 1 or args.stride > 256:
        print(f"error: --stride must be between 1 and 256, got {args.stride}", file=sys.stderr)
        sys.exit(1)

    image_path = Path(args.image)
    if not image_path.exists():
        sys.exit(f"error: no such image: {image_path}")
    out_dir = Path(args.output_dir)
    conf = args.conf
    out_dir.mkdir(parents=True, exist_ok=True)

    img = cv2.imread(str(image_path))
    if img is None:
        sys.exit(f"error: could not read image (unsupported or corrupt): {image_path}")
    h, w = img.shape[:2]
    if h < CHIP_SIZE or w < CHIP_SIZE:
        sys.exit(f"error: image too small ({w}x{h}), need at least {CHIP_SIZE}x{CHIP_SIZE}")
    imgsz = min(4096, max(640, ((max(h, w) + 31) // 32) * 32))

    weights = hf_hub_download(MODEL_REPO, WEIGHTS_FILE)  # cached after first download
    model = YOLO(weights)

    if "road" not in model.names.values():
        sys.exit(f"error: model has no 'road' class: {model.names}")
    road_id = [i for i, name in model.names.items() if name == "road"][0]

    result = model.predict(img, conf=conf, imgsz=imgsz, verbose=False)[0]

    # Build one binary road mask (255 = road) from all road detections.
    road = np.zeros((h, w), dtype=np.uint8)
    for i, cls in enumerate(result.boxes.cls):
        if int(cls) != road_id:
            continue
        mask = result.masks.data[i].cpu().numpy().astype(np.uint8)
        if mask.shape != (h, w):  # mask can come back at model resolution
            mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
        road[mask > 0] = 255

    road, blobs_dropped = filter_road_blobs(road)

    # Drop chips and overlay left over from earlier runs on this image.
    for stale in out_dir.glob(f"{image_path.stem}_road_*.jpg"):
        stale.unlink()
    (out_dir / f"{image_path.stem}_overlay.jpg").unlink(missing_ok=True)

    # Slice the image into full chips and keep the ones covered by road.
    overlay = img.copy() if args.overlay else None
    if overlay is not None:
        road_px = road > 0
        overlay[road_px] = (overlay[road_px] * 0.5 + np.array([0, 0, 255]) * 0.5).astype(np.uint8)

    n = 0
    junk_rejected = 0
    for y in tile_origins(h, args.stride):
        for x in tile_origins(w, args.stride):
            patch = road[y : y + CHIP_SIZE, x : x + CHIP_SIZE]
            road_ratio = patch.mean() / 255
            if road_ratio < args.min_road:
                continue
            if not chip_is_road_shaped(patch):
                junk_rejected += 1
                continue
            tile = img[y : y + CHIP_SIZE, x : x + CHIP_SIZE]
            chip_path = out_dir / f"{image_path.stem}_road_{n}.jpg"
            if not cv2.imwrite(str(chip_path), tile):
                sys.exit(f"error: could not write {chip_path}")
            print(chip_path)
            if overlay is not None:
                cv2.rectangle(overlay, (x, y), (x + CHIP_SIZE - 1, y + CHIP_SIZE - 1), (0, 255, 0), 2)
                cv2.putText(overlay, str(n), (x + 4, y + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA)
            n += 1

    print(f"{n} chips written to {out_dir} (min_road={args.min_road}, conf={conf}, imgsz={imgsz}, stride={args.stride}, blobs_dropped={blobs_dropped}, junk_chips={junk_rejected})")

    if n == 0:
        sys.exit("error: no road-containing chips found")

    if overlay is not None:
        overlay_path = out_dir / f"{image_path.stem}_overlay.jpg"
        if not cv2.imwrite(str(overlay_path), overlay, [cv2.IMWRITE_JPEG_QUALITY, 95]):
            sys.exit(f"error: could not write {overlay_path}")
        print(overlay_path)


if __name__ == "__main__":
    main()
