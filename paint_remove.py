"""Detect road paint by brightness and inpaint it away.

Usage: python paint_remove.py <image_path>
Outputs (next to the input image): <stem>_paintmask.png, <stem>_no_paint.png
"""

import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

TP_DELTA = 22
GRAY_MIN = 125
S_MAX = 52
MIN_PAINT_AREA = 20
WEAK_TP = 14
WEAK_GRAY = 115
WEAK_S = 65


def main() -> int:
    if len(sys.argv) < 2:
        print("usage: python paint_remove.py <image_path>")
        return 1

    script_dir = Path(__file__).resolve().parent
    image = Path(sys.argv[1]).expanduser().resolve()
    if not image.is_file():
        raise FileNotFoundError(f"input image not found: {image}")

    stem = image.stem
    out_dir = image.parent

    # 1. Extract roads with the existing pipeline.
    subprocess.run(
        [sys.executable, str(script_dir / "road_geodeep.py"), str(image), str(out_dir)],
        check=True,
    )

    roads_only_path = out_dir / f"{stem}_roads_only.png"
    roadmask_path = out_dir / f"{stem}_roadmask.png"
    if not roads_only_path.is_file():
        raise FileNotFoundError(f"road_geodeep.py did not write {roads_only_path}")
    if not roadmask_path.is_file():
        raise FileNotFoundError(f"road_geodeep.py did not write {roadmask_path}")

    roads_only = cv2.imread(str(roads_only_path), cv2.IMREAD_COLOR)
    roadmask = cv2.imread(str(roadmask_path), cv2.IMREAD_GRAYSCALE)
    if roads_only is None:
        raise ValueError(f"could not read {roads_only_path}")
    if roadmask is None:
        raise ValueError(f"could not read {roadmask_path}")

    original_bgr = cv2.imread(str(image), cv2.IMREAD_COLOR)
    if original_bgr is None:
        raise ValueError(f"could not read {image}")

    road = roadmask > 127

    # 1b. Use the extracted road mask exactly, with no dilation.
    road_rep = road

    # 2. Local-contrast detection via top-hat on the original grayscale image.
    # Statistics come from original_bgr on purpose: roads_only has black borders
    # that would create fake contrast spikes.
    if not road.any():
        raise ValueError("road mask is empty; nothing to process")
    gray = cv2.cvtColor(original_bgr, cv2.COLOR_BGR2GRAY)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))
    tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel)
    S = cv2.cvtColor(original_bgr, cv2.COLOR_BGR2HSV)[:, :, 1]
    paint = (
        (tophat > TP_DELTA) & (gray > GRAY_MIN) & (S < S_MAX) & road_rep
    ).astype(np.uint8) * 255
    paint = cv2.morphologyEx(paint, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

    # Drop specks: tiny components are noise, not markings.
    num_specks, speck_labels, speck_stats, _ = cv2.connectedComponentsWithStats(
        paint, 8
    )
    for i in range(1, num_specks):
        if speck_stats[i, cv2.CC_STAT_AREA] < MIN_PAINT_AREA:
            paint[speck_labels == i] = 0

    # Hysteresis growing: keep weak candidates only when attached to strong paint.
    road_u8 = road.astype(np.uint8) * 255
    band = cv2.bitwise_and(
        road_u8, cv2.bitwise_not(cv2.erode(road_u8, np.ones((9, 9), np.uint8)))
    )
    # Curbs/gutters live in the boundary band; weak growth there chains from edge-line seeds.
    weak = (
        (tophat > WEAK_TP)
        & (gray > WEAK_GRAY)
        & (S < WEAK_S)
        & road_rep
        & (band == 0)
    ).astype(np.uint8) * 255
    cand = cv2.bitwise_or(paint, weak)
    n3, lab3 = cv2.connectedComponents(cand, 8)
    keep_ids = set(np.unique(lab3[paint > 0]).tolist())
    keep_ids.discard(0)
    grown = np.isin(lab3, list(keep_ids)) & (cand > 0)
    paint = grown.astype(np.uint8) * 255

    # Drop compact blobs (cars); keep elongated blobs (lines/stripes).
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(paint, 8)
    for i in range(1, num_labels):
        x, y, w, h, area = stats[i]
        aspect = max(w, h) / max(1, min(w, h))
        fill = area / (w * h)
        if area < 500 and aspect < 2.2 and fill > 0.5:
            paint[labels == i] = 0

    # Drop edge streaks: bright curbs/gutters run along the mask boundary,
    # while real markings sit inside the road.
    road_u8 = road.astype(np.uint8) * 255
    band = cv2.bitwise_and(
        road_u8, cv2.bitwise_not(cv2.erode(road_u8, np.ones((9, 9), np.uint8)))
    )
    n2, lab2, st2, _ = cv2.connectedComponentsWithStats(paint, 8)
    for i in range(1, n2):
        comp = lab2 == i
        area = st2[i, cv2.CC_STAT_AREA]
        if area < 2000 and float(band[comp].mean()) / 255.0 > 0.7:
            paint[comp] = 0

    # 3. Inpaint the paint away.
    dilated_mask = cv2.dilate(paint, np.ones((3, 3), np.uint8))
    no_paint = cv2.inpaint(roads_only, dilated_mask, 3, cv2.INPAINT_TELEA)

    # 4. Save results.
    paintmask_out = out_dir / f"{stem}_paintmask.png"
    no_paint_out = out_dir / f"{stem}_no_paint.png"
    paint_only_out = out_dir / f"{stem}_paint_only.png"
    paint_overlay_out = out_dir / f"{stem}_paint_overlay.png"

    paint_sel = paint > 0
    paint_only = roads_only.copy()
    paint_only[~paint_sel] = 0
    paint_overlay = cv2.addWeighted(
        roads_only, 0.4, np.full_like(roads_only, (255, 255, 0)), 0.6, 0
    )
    paint_overlay[~paint_sel] = roads_only[~paint_sel]

    if not cv2.imwrite(str(paintmask_out), paint):
        raise OSError(f"could not write {paintmask_out}")
    if not cv2.imwrite(str(no_paint_out), no_paint):
        raise OSError(f"could not write {no_paint_out}")
    if not cv2.imwrite(str(paint_only_out), paint_only):
        raise OSError(f"could not write {paint_only_out}")
    if not cv2.imwrite(str(paint_overlay_out), paint_overlay):
        raise OSError(f"could not write {paint_overlay_out}")

    coverage = float(np.count_nonzero(paint)) / float(np.count_nonzero(road_rep)) * 100.0
    print(
        f"tophat>{TP_DELTA}, gray>{GRAY_MIN}, S<{S_MAX}, min_area={MIN_PAINT_AREA}, "
        f"weak: tophat>{WEAK_TP}, gray>{WEAK_GRAY}, S<{WEAK_S}, "
        "road: exact mask"
    )
    print(f"paint coverage: {coverage:.1f}%")
    print(f"paint mask: {paintmask_out}")
    print(f"no paint:   {no_paint_out}")
    print(f"paint only: {paint_only_out}")
    print(f"overlay:    {paint_overlay_out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
