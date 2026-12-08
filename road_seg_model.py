"""Clone experiment: road extraction with a dedicated satellite segmentation model.

Usage:
    python road_seg_model.py <satellite_image> [output_dir=seg]

Uses mfaytin/mask2former-satellite (fine-tuned on OpenEarthMap, 9 land-cover
classes) and keeps ONLY class 4 = Road. Writes the same output pair as
road_paint.py so results are directly comparable:
    <stem>_roadmask.png, <stem>_roads_only.png
The main pipeline (road_paint.py, road_chip.py) is untouched.

Requires: transformers (pip install transformers).
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from transformers import AutoImageProcessor, Mask2FormerForUniversalSegmentation

MODEL_ID = "mfaytin/mask2former-satellite"
ROAD_CLASS = 4  # OpenEarthMap class id: Road (0 bg, 1 bareland, 2 grass, 3 pavement, 5 tree, 6 water, 7 cropland, 8 building)


def main() -> None:
    parser = argparse.ArgumentParser(description="Roads-only image via a dedicated satellite road-segmentation model.")
    parser.add_argument("image", help="satellite image to process")
    parser.add_argument("output_dir", nargs="?", default="seg", help="directory for outputs (default: seg)")
    args = parser.parse_args()

    image_path = Path(args.image)
    if not image_path.exists():
        sys.exit(f"error: no such image: {image_path}")
    img = cv2.imread(str(image_path))
    if img is None:
        sys.exit(f"error: could not read image: {image_path}")
    h, w = img.shape[:2]
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    processor = AutoImageProcessor.from_pretrained(MODEL_ID)
    model = Mask2FormerForUniversalSegmentation.from_pretrained(MODEL_ID)
    model.eval()

    inputs = processor(images=rgb, return_tensors="pt")
    with torch.no_grad():
        outputs = model(**inputs)
    seg = processor.post_process_semantic_segmentation(outputs, target_sizes=[(h, w)])[0]
    seg = seg.cpu().numpy()
    road = ((seg == ROAD_CLASS) * 255).astype(np.uint8)

    road_px = int((road > 0).sum())
    if road_px == 0:
        sys.exit("error: no roads detected")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    mask_path = out_dir / f"{image_path.stem}_roadmask.png"
    only_path = out_dir / f"{image_path.stem}_roads_only.png"
    cv2.imwrite(str(mask_path), road)
    roads_only = img.copy()
    roads_only[road == 0] = 0
    cv2.imwrite(str(only_path), roads_only)
    print(mask_path)
    print(only_path)
    print(f"road coverage: {100 * road_px / (h * w):.1f}% of image ({road_px} px)")


if __name__ == "__main__":
    main()
