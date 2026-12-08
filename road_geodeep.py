"""Clone experiment: road extraction with the GeoDeep ONNX segmenter.

Usage:
    python road_geodeep.py <satellite_image> [output_dir=geodeep] [--scale 1.0]

Model: UAV4GEO GeoDeep 'roads' — semantic segmentation trained on Google Earth
satellite imagery, binary road/not-road, 512x512 tiles, 15% tile overlap,
threshold 0.5, ~21 cm/px training resolution. --scale 2 upscales the image 2x
before inference (use when roads appear too narrow for the model), plus the
validated mask cleanup chain (shape filter, color gate, opening/closing, hole
fill, prune).
Outputs the same pair as road_paint.py: <stem>_roadmask.png, <stem>_roads_only.png.
The main pipeline is untouched.
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download

MODEL_REPO = "UAV4GEO/GeoDeep-Models"  # HF dataset repo hosting the ONNX
MODEL_FILE = "road_segmentation_model_with_metadata_26_10_22.onnx"
TILE = 512
STRIDE = int(TILE * 0.85)  # 15% overlap, per the model's own metadata
THRESH = 0.5               # seg_thresh, per the model's own metadata
PAD = TILE                 # reflect-pad so every image pixel is covered by tiles
MIN_ELONG = 3.0   # bbox length/width a road must have
MAX_FILL = 0.40   # max bbox solid fraction for compact shapes
VEG_H_MIN, VEG_H_MAX = 35, 85  # OpenCV hue range of green vegetation
VEG_S_MIN = 40     # saturation needed to count as vegetation
NOISE_S_MAX = 110  # mask pixels more saturated than this are not road
OPEN_KERNEL = 5   # px, morphological opening to shave edge teeth/spurs
CLOSE_KERNEL = 9  # px, morphological closing to fill pinholes
HOLE_MAX_PX = 2500  # fill enclosed black islands smaller than this
MIN_COMPONENT_PX = 150  # drop isolated mask components smaller than this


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
    parser = argparse.ArgumentParser(description="Roads-only image via the GeoDeep satellite road segmenter.")
    parser.add_argument("image", help="satellite image to process")
    parser.add_argument("output_dir", nargs="?", default="geodeep", help="directory for outputs (default: geodeep)")
    parser.add_argument("--scale", type=float, default=1.0, help="upscale image before inference (try 2.0 if roads are missed)")
    args = parser.parse_args()

    image_path = Path(args.image)
    if not image_path.exists():
        sys.exit(f"error: no such image: {image_path}")
    img = cv2.imread(str(image_path))
    if img is None:
        sys.exit(f"error: could not read image: {image_path}")
    h0, w0 = img.shape[:2]

    if args.scale != 1.0:
        img_s = cv2.resize(img, None, fx=args.scale, fy=args.scale, interpolation=cv2.INTER_CUBIC)
    else:
        img_s = img
    h, w = img_s.shape[:2]

    weights = hf_hub_download(repo_id=MODEL_REPO, filename=MODEL_FILE, repo_type="dataset")
    sess = ort.InferenceSession(weights, providers=["CPUExecutionProvider"])

    canvas = cv2.copyMakeBorder(img_s, PAD, PAD, PAD, PAD, cv2.BORDER_REFLECT)
    ch, cw = canvas.shape[:2]
    prob = np.zeros((ch, cw), dtype=np.float32)
    count = np.zeros((ch, cw), dtype=np.float32)

    for y in range(0, ch - TILE + 1, STRIDE):
        for x in range(0, cw - TILE + 1, STRIDE):
            tile = canvas[y : y + TILE, x : x + TILE]
            rgb = cv2.cvtColor(tile, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            inp = rgb.transpose(2, 0, 1)[None]
            out = sess.run(["output"], {"input": inp})[0][0]  # (2, 512, 512)
            e = np.exp(out - out.max(axis=0, keepdims=True))
            p = e / e.sum(axis=0, keepdims=True)
            prob[y : y + TILE, x : x + TILE] += p[1]
            count[y : y + TILE, x : x + TILE] += 1.0

    prob = prob / np.maximum(count, 1.0)
    road_prob = prob[PAD : PAD + h, PAD : PAD + w]
    mask_full = ((road_prob >= THRESH) * 255).astype(np.uint8)
    # Cleanup chain (from road_paint.py), run at img_s size so the color gate
    # matches pixel indices; mask is resized back to original size afterwards.
    if args.scale != 1.0:
        road = cv2.resize(mask_full, (w, h), interpolation=cv2.INTER_NEAREST)
    else:
        road = mask_full

    road, blobs_dropped = filter_road_blobs(road)

    # Color gate: roads are asphalt-like; remove vegetation-colored or strongly
    # saturated pixels (green park, colored rooftops, dirt) from the mask.
    hsv = cv2.cvtColor(img_s, cv2.COLOR_BGR2HSV)
    Hc, Sc = hsv[..., 0], hsv[..., 1]
    junk_color = (((Hc >= VEG_H_MIN) & (Hc <= VEG_H_MAX)) & (Sc >= VEG_S_MIN)) | (Sc >= NOISE_S_MAX)
    color_gated = int(((road > 0) & junk_color).sum())
    road[(road > 0) & junk_color] = 0

    # Shave edge teeth/spurs, then fill pinholes/notches inside roads.
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (OPEN_KERNEL, OPEN_KERNEL))
    road = cv2.morphologyEx(road, cv2.MORPH_OPEN, kernel, iterations=1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (CLOSE_KERNEL, CLOSE_KERNEL))
    road = cv2.morphologyEx(road, cv2.MORPH_CLOSE, kernel, iterations=2)

    # Fill enclosed holes (border-connected black is between-roads space).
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

    if args.scale != 1.0:
        mask = cv2.resize(road, (w0, h0), interpolation=cv2.INTER_NEAREST)
    else:
        mask = road

    road_px = int((mask > 0).sum())
    if road_px == 0:
        sys.exit("error: no roads detected")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    mask_path = out_dir / f"{image_path.stem}_roadmask.png"
    only_path = out_dir / f"{image_path.stem}_roads_only.png"
    cv2.imwrite(str(mask_path), mask)
    roads_only = img.copy()
    roads_only[mask == 0] = 0
    cv2.imwrite(str(only_path), roads_only)
    print(mask_path)
    print(only_path)
    print(f"road coverage: {100 * road_px / (h0 * w0):.1f}% of image ({road_px} px, scale={args.scale}, blobs_dropped={blobs_dropped}, color_gated={color_gated}, holes_filled={holes_filled}, pruned={pruned})")


if __name__ == "__main__":
    main()
