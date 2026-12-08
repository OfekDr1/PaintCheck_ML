"""PaintCheck pipeline - road mask + classical road-paint detection.

PARKED: experimental light-based paint scorer (kept for reference).

Usage:
    python road_paint.py <satellite_image> [output_dir] [conf]

Runs a YOLOv8 road-segmentation model over the image, filters the road
blobs, then finds white/yellow paint pixels inside the road mask and
writes the road mask, the paint mask and a combined overlay, plus a scoremap
(tile scores drawn on road areas only). The masks are exact;
overlay highlights are dilated for visibility.
Prints an estimated 0-100 'paint remaining' score (light-based heuristic, no model).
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

PAINT_V_DELTA = 40  # paint must be this much brighter than the road's own median V
PAINT_V_FLOOR = 140  # never go below this absolute brightness
PAINT_S_MAX = 80  # white paint: low saturation
PAINT_H_YELLOW = (20, 35)  # yellow paint hue range (OpenCV 0-180)
PAINT_S_YELLOW_MIN = 80  # yellow paint: saturated
PAINT_V_YELLOW_MIN = 120  # yellow paint: not too dark
MIN_PAINT_AREA = 8  # px, drop smaller specks
PAINT_FAT_DIM = 10  # px, drop paint components whose bbox min side is fatter (vehicles, paving)

PAINT_REF_FRACTION = 0.06  # fraction of freshly-marked asphalt covered by paint (calibration knob)
SCORE_TILE_ROAD = 0.50    # a scored tile must be mostly road
MIN_STRETCH_PX = 1000     # px, road components smaller than this get no stretch score
SCORE_GREEN = 70          # tile score >= this -> green box
SCORE_ORANGE = 30         # tile score >= this (and < green) -> orange box; below -> magenta
TILE = 256                # score tile size
TILE_STRIDE = 128         # score tile stride


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog=Path(sys.argv[0]).name,
        description="Detect roads, then road paint, in a satellite image.",
    )
    parser.add_argument("image", help="satellite image to analyse")
    parser.add_argument("output_dir", nargs="?", default="paint", help="directory for outputs (default: paint)")
    parser.add_argument("conf", nargs="?", type=float, default=DEFAULT_CONF, help=f"detection confidence (default: {DEFAULT_CONF})")
    return parser.parse_args()


def tile_origins(size: int, stride: int) -> list[int]:
    """Origins at `stride` spacing, plus an edge-aligned tile if needed."""
    starts = list(range(0, size - TILE + 1, stride))
    if starts[-1] != size - TILE:
        starts.append(size - TILE)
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


def detect_paint(img, road):
    """Return (cleaned paint mask, number of specks removed, auto V threshold) inside the road mask."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    hch, sch, vch = cv2.split(hsv)

    v_thr = max(PAINT_V_FLOOR, int(np.median(vch[road > 0])) + PAINT_V_DELTA)
    white = (vch >= v_thr) & (sch <= PAINT_S_MAX)
    yellow = (
        (hch >= PAINT_H_YELLOW[0])
        & (hch <= PAINT_H_YELLOW[1])
        & (sch >= PAINT_S_YELLOW_MIN)
        & (vch >= PAINT_V_YELLOW_MIN)
    )

    paint = ((white | yellow) & (road > 0)).astype(np.uint8) * 255

    num, labels, stats, _ = cv2.connectedComponentsWithStats((paint > 0).astype("uint8"), connectivity=8)
    clean = np.zeros_like(paint)
    dropped = 0
    for i in range(1, num):
        if stats[i, cv2.CC_STAT_AREA] < MIN_PAINT_AREA:
            dropped += 1
            continue
        if min(stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT]) > PAINT_FAT_DIM:
            dropped += 1
            continue
        clean[labels == i] = 255
    return clean, dropped, v_thr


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

    road_px = int((road > 0).sum())
    if road_px == 0:
        sys.exit("error: no roads detected")

    paint, dropped, v_thr = detect_paint(img, road)
    paint_px = int((paint > 0).sum())

    # Light-based "paint remaining" score: how much of the road carries paint.
    paint_frac = (paint > 0).sum() / max(1, (road > 0).sum())
    score = int(min(100, round(100 * paint_frac / PAINT_REF_FRACTION)))

    # Score each connected road component ("stretch") on its own.
    num_stretch, labels, stats, _ = cv2.connectedComponentsWithStats((road > 0).astype("uint8"), connectivity=8)
    stretch_scores = []
    for i in range(1, num_stretch):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < MIN_STRETCH_PX:
            continue
        comp = labels == i
        paint_frac_c = (paint[comp] > 0).sum() / max(1, area)
        score_c = int(min(100, round(100 * paint_frac_c / PAINT_REF_FRACTION)))
        stretch_scores.append((area, paint_frac_c, score_c))
    stretch_scores.sort(key=lambda t: t[0], reverse=True)

    print(f"road stretches (components >= {MIN_STRETCH_PX} px):")
    for k, (area, paint_frac_c, score_c) in enumerate(stretch_scores[:12], start=1):
        print(f"stretch {k}: {area} px road, paint {paint_frac_c*100:.1f}%, score {score_c}/100")
    if len(stretch_scores) > 12:
        print(f"... and {len(stretch_scores) - 12} more")

    tile_rows = []
    xs = tile_origins(w, TILE_STRIDE)
    for y in tile_origins(h, TILE_STRIDE):
        row = []
        for x in xs:
            road_patch = road[y : y + TILE, x : x + TILE]
            paint_patch = paint[y : y + TILE, x : x + TILE]
            if (road_patch > 0).sum() / float(road_patch.size) < SCORE_TILE_ROAD:
                row.append(".")
                continue
            tile_frac = (paint_patch > 0).sum() / max(1, (road_patch > 0).sum())
            row.append(int(min(100, round(100 * tile_frac / PAINT_REF_FRACTION))))
        tile_rows.append((y, row))

    print("tile paint-left scores (0-100, '.' = tile mostly not road):")
    col_width = max([len(str(cell)) for _, row in tile_rows for cell in row] or [1])
    for y, row in tile_rows:
        print(f"y={y}: " + " ".join(str(cell).rjust(col_width) for cell in row))

    stem = image_path.stem
    roadmask_path = out_dir / f"{stem}_roadmask.png"
    paintmask_path = out_dir / f"{stem}_paintmask.png"
    overlay_path = out_dir / f"{stem}_paint_overlay.jpg"
    scoremap_path = out_dir / f"{stem}_scoremap.jpg"

    if not cv2.imwrite(str(roadmask_path), road):
        sys.exit(f"error: could not write {roadmask_path}")
    print(roadmask_path)

    if not cv2.imwrite(str(paintmask_path), paint):
        sys.exit(f"error: could not write {paintmask_path}")
    print(paintmask_path)

    overlay = img.copy()
    road_pixels = road > 0
    overlay[road_pixels] = (overlay[road_pixels] * 0.5 + np.array([0, 0, 255]) * 0.5).astype(np.uint8)
    paint_render = cv2.dilate(paint, np.ones((5, 5), np.uint8))
    paint_pixels = paint_render > 0
    overlay[paint_pixels] = (overlay[paint_pixels] * 0.5 + np.array([255, 255, 0]) * 0.5).astype(np.uint8)

    scoremap = np.array(overlay).copy()
    for y, row in tile_rows:
        for x, cell in zip(xs, row):
            if cell == ".":
                continue
            if cell >= SCORE_GREEN:
                color = (0, 255, 0)
            elif cell >= SCORE_ORANGE:
                color = (0, 165, 255)
            else:
                color = (255, 0, 255)
            road_patch = road[y : y + TILE, x : x + TILE]
            road_mask = road_patch > 0
            if not road_mask.any():
                continue
            tile_view = scoremap[y : y + TILE, x : x + TILE]
            tile_view[road_mask] = (tile_view[road_mask] * 0.65 + np.array(color) * 0.35).astype(np.uint8)
            ys, xt = np.nonzero(road_patch)
            cv2.putText(
                scoremap,
                str(cell),
                (x + int(xt.mean()), y + int(ys.mean())),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA,
            )
    cv2.putText(scoremap, "road paint-left score (roads only)", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(scoremap, "green>=70  orange>=30  magenta<30", (8, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)

    if not cv2.imwrite(str(overlay_path), overlay, [cv2.IMWRITE_JPEG_QUALITY, 95]):
        sys.exit(f"error: could not write {overlay_path}")
    print(overlay_path)

    if not cv2.imwrite(str(scoremap_path), scoremap, [cv2.IMWRITE_JPEG_QUALITY, 95]):
        sys.exit(f"error: could not write {scoremap_path}")
    print(scoremap_path)

    road_pct = 100.0 * road_px / float(h * w)
    paint_pct = 100.0 * paint_px / float(road_px)
    print(
        f"road coverage: {road_pct:.1f}% of image; "
        f"paint on roads: {paint_px} px = {paint_pct:.1f}% of road area (components dropped: {dropped}), v_thr={v_thr}"
    )
    print(
        f"estimated paint remaining (all detected road): {score}/100 "
        f"(paint covers {paint_frac*100:.1f}% of road; fresh-road reference {PAINT_REF_FRACTION*100:.0f}%)"
    )


if __name__ == "__main__":
    main()
