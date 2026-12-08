"""Step 1.5: keep only the roads.

Usage:
    python road_paint.py <satellite_image> [output_dir] [conf]

Step 1.5: keep only the roads. Writes the road mask and a roads-only image
(road pixels keep original colors, everything else black); small holes inside
roads are filled, and non-asphalt-colored pixels and tiny fragments are removed.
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
MIN_ELONG = 3.0  # bbox length/width a road must have
MAX_FILL = 0.40  # max bbox solid fraction for compact shapes
CLOSE_KERNEL = 9   # px, morphological closing kernel to fill pinholes inside roads
HOLE_MAX_PX = 2500  # fill enclosed black islands smaller than this (bigger = courtyards etc, keep black)
VEG_H_MIN, VEG_H_MAX = 35, 85  # OpenCV hue range of green vegetation
VEG_S_MIN = 40     # saturation needed to count as vegetation
NOISE_S_MAX = 110  # mask pixels more saturated than this are not road (vivid roofs/cars)
MIN_COMPONENT_PX = 150  # drop isolated mask components smaller than this


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog=Path(sys.argv[0]).name,
        description="Keep only the roads in a satellite image.",
    )
    parser.add_argument("image", help="satellite image to analyse")
    parser.add_argument("output_dir", nargs="?", default="paint", help="directory for outputs (default: paint)")
    parser.add_argument("conf", nargs="?", type=float, default=DEFAULT_CONF, help=f"detection confidence (default: {DEFAULT_CONF})")
    return parser.parse_args()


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


def main() -> None:
    args = parse_args()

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

    # Color gate: roads are asphalt-like; remove vegetation-colored or strongly
    # saturated pixels (green park, colored rooftops, dirt) from the mask.
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    Hc, Sc = hsv[..., 0], hsv[..., 1]
    junk_color = (((Hc >= VEG_H_MIN) & (Hc <= VEG_H_MAX)) & (Sc >= VEG_S_MIN)) | (Sc >= NOISE_S_MAX)
    color_gated = int(((road > 0) & junk_color).sum())
    road[(road > 0) & junk_color] = 0

    # Fill pinholes/notches inside roads (closing), then enclosed holes.
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (CLOSE_KERNEL, CLOSE_KERNEL))
    road = cv2.morphologyEx(road, cv2.MORPH_CLOSE, kernel, iterations=2)
    inv = (road == 0).astype(np.uint8)
    n_inv, labels_inv, stats_inv, _ = cv2.connectedComponentsWithStats(inv, connectivity=4)
    border = set(np.unique(np.concatenate([labels_inv[0, :], labels_inv[-1, :], labels_inv[:, 0], labels_inv[:, -1]])))
    holes_filled = 0
    for i in range(1, n_inv):
        if i in border:
            continue  # connected to image edge = between-roads space, not a hole
        if stats_inv[i, cv2.CC_STAT_AREA] <= HOLE_MAX_PX:
            road[labels_inv == i] = 255
            holes_filled += 1

    # Prune isolated tiny fragments (roof slivers, specks).
    n_road, labels_road, stats_road, _ = cv2.connectedComponentsWithStats((road > 0).astype("uint8"), connectivity=8)
    pruned = 0
    for i in range(1, n_road):
        if stats_road[i, cv2.CC_STAT_AREA] < MIN_COMPONENT_PX:
            road[labels_road == i] = 0
            pruned += 1

    road_px = int((road > 0).sum())
    if road_px == 0:
        sys.exit("error: no roads detected")

    stem = image_path.stem
    roadmask_path = out_dir / f"{stem}_roadmask.png"
    roads_only_path = out_dir / f"{stem}_roads_only.png"

    if not cv2.imwrite(str(roadmask_path), road):
        sys.exit(f"error: could not write {roadmask_path}")
    print(roadmask_path)

    roads_only = img.copy()
    roads_only[road == 0] = 0
    if not cv2.imwrite(str(roads_only_path), roads_only):
        sys.exit(f"error: could not write {roads_only_path}")
    print(roads_only_path)

    road_pct = 100.0 * road_px / float(h * w)
    print(f"road coverage: {road_pct:.1f}% of image ({road_px} px, holes filled: {holes_filled}, color-gated: {color_gated}, pruned: {pruned})")


if __name__ == "__main__":
    main()
