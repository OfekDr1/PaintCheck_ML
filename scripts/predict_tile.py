#!/usr/bin/env python
"""End-to-end PaintCheck inference for one satellite tile.

A full tile goes in; per-road-stretch paint scores (0-100) and an annotated
overlay come out.

Flow::

    tile -> GeoDeep road mask -> connected-component road stretches
         -> oriented-rect chips (<=512px tiles, 224x224 model inputs)
         -> PaintVisionModel scores -> per-stretch aggregation -> outputs

Everything happens in memory: chip arrays and masks are handed straight to
the vision model and additionally written as PNGs so the user can inspect
exactly what was scored. No dataset manifest is involved.

Chip tiling scheme
------------------
Each road-stretch component is ortho-rectified through its ``minAreaRect``
(the rect is first grown by ``predict.margin_px``).  The warped rect is then
split along its long axis into windows of at most ``MAX_CHIP_LONG_PX`` (512)
pixels.  Window starts are evenly spaced so consecutive windows overlap by at
least 15% of the window length (``CHIP_OVERLAP``); when the long side divides
evenly the overlap is exactly ~15%.  Every window (and the component-local
mask) is resized to ``vision.img_size`` (224x224, square), matching the
training distribution.  If a compact component is also huge across its short
axis, that window is down-scaled so its long side stays <= 512 before the
final resize.

Usage::

    .venv\\Scripts\\python.exe scripts\\predict_tile.py examples\\10_input_junction_zoom19.png
    .venv\\Scripts\\python.exe scripts\\predict_tile.py tile.png --device cpu
    .venv\\Scripts\\python.exe scripts\\predict_tile.py tile.png --output out/run1 --min-stretch-px 3000
    .venv\\Scripts\\python.exe scripts\\predict_tile.py tile.png --checkpoint checkpoints\\vision.pt
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from src.config import cfg_get, load_config, repo_root, set_global_seed  # noqa: E402
from src.models.vision_regressor import (  # noqa: E402
    DEFAULT_IMG_SIZE,
    DEFAULT_MODEL_NAME,
    PaintVisionModel,
    describe_device,
)
from src.road_extraction.geodeep import extract_roads, load_session  # noqa: E402

#: Longest chip side (source pixels) before the final square resize.
MAX_CHIP_LONG_PX = 512
#: Minimum overlap between consecutive windows of one long stretch.
CHIP_OVERLAP = 0.15
#: Stretch mean score at/above which the overlay is "monitor" (yellow).
MONITOR_SCORE = 70.0
#: Chips per vision forward pass.
BATCH_SIZE = 32

COLOR_REPAINT = (0, 0, 255)  # red
COLOR_MONITOR = (0, 255, 255)  # yellow
COLOR_OK = (0, 200, 0)  # green
COLOR_ROAD = (255, 255, 255)  # white contours


# --------------------------------------------------------------------------- #
# CLI / helpers
# --------------------------------------------------------------------------- #
def _parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Score every road stretch of a satellite tile and render an overlay."
    )
    parser.add_argument("image", help="input tile (BGR image readable by cv2.imread)")
    parser.add_argument(
        "--config",
        default="configs/default.yaml",
        help="config YAML (default: configs/default.yaml)",
    )
    parser.add_argument(
        "--checkpoint",
        default="checkpoints/vision.pt",
        help="fine-tuned vision checkpoint (default: checkpoints/vision.pt)",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="output directory (default: output/scored/<tile stem>/)",
    )
    parser.add_argument(
        "--scale",
        type=float,
        default=None,
        help="GeoDeep upscale factor (default: predict.geodeep_scale from config)",
    )
    parser.add_argument(
        "--device",
        choices=["auto", "cuda", "cpu"],
        default="auto",
        help="device preference for the vision model (default: auto)",
    )
    parser.add_argument(
        "--min-stretch-px",
        type=int,
        default=None,
        help="minimum road-stretch area in pixels (default: predict.min_stretch_px)",
    )
    return parser.parse_args(argv)


def _resolve_checkpoint(value: str) -> Path:
    """Resolve a checkpoint path; relative paths fall back to the repo root."""
    path = Path(value).expanduser()
    if not path.is_absolute() and not path.exists():
        path = repo_root() / path
    return path


def _score_color(score: float, threshold: float) -> tuple:
    if score < threshold:
        return COLOR_REPAINT
    if score < MONITOR_SCORE:
        return COLOR_MONITOR
    return COLOR_OK


# --------------------------------------------------------------------------- #
# rotated-rect cropping
# --------------------------------------------------------------------------- #
def _expanded_box(rect, margin: float):
    """Grow ``rect`` by ``margin`` on every side and return (pts, long, short).

    ``pts`` is ordered such that ``pts[0] -> pts[1]`` follows the long side and
    ``pts[0] -> pts[3]`` follows the short side, so the four corners can be
    mapped to ``(0,0), (long,0), (long,short), (0,short)``.
    """
    (cx, cy), (w, h), angle = rect
    expanded = (
        (float(cx), float(cy)),
        (float(w) + 2.0 * margin, float(h) + 2.0 * margin),
        float(angle),
    )
    pts = cv2.boxPoints(expanded).astype(np.float32)
    edge0 = pts[1] - pts[0]
    edge1 = pts[2] - pts[1]
    len0 = float(np.hypot(edge0[0], edge0[1]))
    len1 = float(np.hypot(edge1[0], edge1[1]))
    if len1 > len0:
        pts = np.roll(pts, -1, axis=0)
        len0, len1 = len1, len0
    return pts, len0, len1


def _warp_rect(image_bgr, component_mask, pts, long_len: float, short_len: float):
    """Ortho-rectify the (already expanded) rect into a ``long x short`` crop.

    Image sampling replicates the nearest border pixel when the rect reaches
    outside the tile; the mask samples 0 outside the tile.
    """
    out_w = max(1, int(round(long_len)))
    out_h = max(1, int(round(short_len)))
    src = np.float32([pts[0], pts[1], pts[3]])
    dst = np.float32([[0.0, 0.0], [float(out_w), 0.0], [0.0, float(out_h)]])
    matrix = cv2.getAffineTransform(src, dst)
    warped_image = cv2.warpAffine(
        image_bgr,
        matrix,
        (out_w, out_h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    warped_mask = cv2.warpAffine(
        component_mask,
        matrix,
        (out_w, out_h),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    return warped_image, warped_mask


def _split_spans(width: int, max_len: int = MAX_CHIP_LONG_PX, overlap: float = CHIP_OVERLAP):
    """Return ``[(x0, x1), ...]`` windows along the long axis of ``width`` px.

    Starts are evenly distributed so consecutive windows always overlap by at
    least ``overlap`` (15%); a rect shorter than ``max_len`` yields one window.
    """
    width = max(1, int(width))
    if width <= max_len:
        return [(0, width)]
    step = max(1, int(round(max_len * (1.0 - overlap))))
    count = 1 + int(math.ceil((width - max_len) / float(step)))
    span = float(width - max_len)
    starts = [int(round(span * i / float(count - 1))) for i in range(count)]
    starts[0], starts[-1] = 0, width - max_len
    return [(start, start + max_len) for start in starts]


def _make_chip(crop_bgr, crop_mask, chip_size: int):
    """Resize one ortho-rectified window to a square chip + binary mask."""
    height, width = crop_bgr.shape[:2]
    # Safety net for compact huge blobs: keep the longest side <= 512 px.
    if max(height, width) > MAX_CHIP_LONG_PX:
        factor = MAX_CHIP_LONG_PX / float(max(height, width))
        new_size = (max(1, int(round(width * factor))), max(1, int(round(height * factor))))
        crop_bgr = cv2.resize(crop_bgr, new_size, interpolation=cv2.INTER_AREA)
        crop_mask = cv2.resize(crop_mask, new_size, interpolation=cv2.INTER_NEAREST)
    chip = cv2.resize(crop_bgr, (chip_size, chip_size), interpolation=cv2.INTER_AREA)
    chip_mask = cv2.resize(crop_mask, (chip_size, chip_size), interpolation=cv2.INTER_NEAREST)
    chip_mask = np.where(chip_mask > 127, 255, 0).astype(np.uint8)
    return chip, chip_mask


# --------------------------------------------------------------------------- #
# overlay rendering
# --------------------------------------------------------------------------- #
def _draw_text(img, text, center, scale, thickness):
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), _ = cv2.getTextSize(text, font, scale, thickness)
    org = (int(round(center[0] - tw / 2.0)), int(round(center[1] + th / 2.0)))
    cv2.putText(img, text, org, font, scale, (0, 0, 0), thickness + 3, cv2.LINE_AA)
    cv2.putText(img, text, org, font, scale, (255, 255, 255), thickness, cv2.LINE_AA)


def _draw_legend(img, threshold: float):
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.9
    thickness = 2
    pad = 14
    swatch_w, swatch_h = 28, 20
    line_h = 36
    lines = [
        (f"repaint soon  (< {threshold:g})", COLOR_REPAINT),
        (f"monitor  ({threshold:g} - {MONITOR_SCORE:g})", COLOR_MONITOR),
        (f"OK  (>= {MONITOR_SCORE:g})", COLOR_OK),
    ]
    text_widths = [cv2.getTextSize(t, font, font_scale, thickness)[0][0] for t, _ in lines]
    box_w = max(text_widths) + swatch_w + pad * 3 + 10
    box_h = pad * 2 + line_h * len(lines)
    x0, y0 = 12, 12
    x1, y1 = min(img.shape[1] - 1, x0 + box_w), min(img.shape[0] - 1, y0 + box_h)
    cv2.rectangle(img, (x0, y0), (x1, y1), (0, 0, 0), -1)
    cv2.rectangle(img, (x0, y0), (x1, y1), (255, 255, 255), 1)
    for index, (text, color) in enumerate(lines):
        top = y0 + pad + line_h * index
        cv2.rectangle(img, (x0 + pad, top), (x0 + pad + swatch_w, top + swatch_h), color, -1)
        cv2.rectangle(img, (x0 + pad, top), (x0 + pad + swatch_w, top + swatch_h), (0, 0, 0), 1)
        cv2.putText(
            img,
            text,
            (x0 + pad + swatch_w + 10, top + swatch_h - 2),
            font,
            font_scale,
            (255, 255, 255),
            thickness,
            cv2.LINE_AA,
        )


def _render_overlay(tile, road_mask, stretch_infos, threshold: float, out_path: Path):
    overlay = tile.copy()
    contours, _ = cv2.findContours(
        (road_mask > 0).astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE
    )
    cv2.drawContours(overlay, contours, -1, COLOR_ROAD, 1, cv2.LINE_AA)

    height, width = overlay.shape[:2]
    rect_thickness = max(2, int(round(min(height, width) / 300.0)))
    text_scale = float(np.clip(min(height, width) / 400.0, 2.0, 4.0))
    text_thickness = max(2, int(round(text_scale)))

    for info in stretch_infos:
        color = _score_color(info["mean_score"], threshold)
        cv2.polylines(
            overlay,
            [np.round(info["rect_pts"]).astype(np.int32)],
            True,
            color,
            rect_thickness,
            cv2.LINE_AA,
        )
        _draw_text(
            overlay,
            f"{info['mean_score']:.1f}",
            (info["centroid_x"], info["centroid_y"]),
            text_scale,
            text_thickness,
        )

    _draw_legend(overlay, threshold)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), overlay)
    return out_path


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main(argv=None) -> int:
    args = _parse_args(argv)

    cfg = load_config(args.config)
    set_global_seed(int(cfg_get(cfg, "seed", 42)))

    min_stretch_px = int(
        args.min_stretch_px
        if args.min_stretch_px is not None
        else cfg_get(cfg, "predict.min_stretch_px", 2000)
    )
    margin_px = float(cfg_get(cfg, "predict.margin_px", 10))
    scale = float(
        args.scale
        if args.scale is not None
        else cfg_get(cfg, "predict.geodeep_scale", 1.25)
    )
    threshold = float(cfg_get(cfg, "data.decision_threshold", 50.0))
    chip_size = int(cfg_get(cfg, "vision.img_size", DEFAULT_IMG_SIZE))
    model_name_default = str(cfg_get(cfg, "vision.model_name", DEFAULT_MODEL_NAME))

    tile_path = Path(args.image).expanduser().resolve()
    tile = cv2.imread(str(tile_path), cv2.IMREAD_COLOR)
    if tile is None:
        print(f"error: could not read tile: {tile_path}", file=sys.stderr)
        return 1
    stem = tile_path.stem

    out_dir = (
        Path(args.output).expanduser()
        if args.output
        else Path("output") / "scored" / stem
    )
    out_dir = out_dir.resolve()
    chips_dir = out_dir / "chips"
    masks_dir = out_dir / "chips_masks"
    chips_dir.mkdir(parents=True, exist_ok=True)
    masks_dir.mkdir(parents=True, exist_ok=True)

    print(f"tile      : {tile_path} ({tile.shape[1]}x{tile.shape[0]})")
    print(f"output    : {out_dir}")

    # 1. GeoDeep road extraction ------------------------------------------- #
    session = load_session()
    t0 = time.perf_counter()
    road_mask, geodeep_stats = extract_roads(tile, scale=scale, sess=session)
    geodeep_seconds = time.perf_counter() - t0
    print(
        "[geodeep] "
        f"coverage={geodeep_stats['coverage_pct']:.2f}% | "
        f"road_px={geodeep_stats['road_px']} | "
        f"scale={geodeep_stats['scale']:.2f} | "
        f"image={geodeep_stats['image_w']}x{geodeep_stats['image_h']} | "
        f"blobs_dropped={geodeep_stats.get('blobs_dropped', 0)} | "
        f"color_gated={geodeep_stats.get('color_gated', 0)} | "
        f"bright_gated={geodeep_stats.get('bright_gated', 0)} | "
        f"holes_filled={geodeep_stats.get('holes_filled', 0)} | "
        f"pruned={geodeep_stats.get('pruned', 0)} | "
        f"{geodeep_seconds:.1f}s"
    )

    if not np.any(road_mask > 0):
        print("error: GeoDeep returned an empty road mask; nothing to score", file=sys.stderr)
        return 1

    # 2. Stretch extraction ------------------------------------------------ #
    num_labels, labels, comp_stats, _ = cv2.connectedComponentsWithStats(
        (road_mask > 0).astype(np.uint8), connectivity=8
    )
    components = [
        index
        for index in range(1, num_labels)
        if int(comp_stats[index, cv2.CC_STAT_AREA]) >= min_stretch_px
    ]
    if not components:
        print(
            f"error: no road stretch with area >= {min_stretch_px} px "
            f"(mask components found: {num_labels - 1})",
            file=sys.stderr,
        )
        return 1
    # Largest roads first -> stable, meaningful stretch ids (s00 = biggest).
    components.sort(key=lambda index: int(comp_stats[index, cv2.CC_STAT_AREA]), reverse=True)

    chip_arrays: list = []
    mask_arrays: list = []
    chip_rows = []
    stretch_infos = []
    print(
        f"stretches : {len(components)} component(s) >= {min_stretch_px}px "
        f"(of {num_labels - 1} mask component(s))"
    )

    for s_idx, comp_index in enumerate(components):
        stretch_id = f"tile_{stem}_s{s_idx:02d}"
        ys, xs = np.nonzero(labels == comp_index)
        rect = cv2.minAreaRect(np.column_stack([xs, ys]).astype(np.float32))
        component_mask = np.zeros(road_mask.shape, dtype=np.uint8)
        component_mask[labels == comp_index] = 255

        rect_pts, long_len, short_len = _expanded_box(rect, margin_px)
        warped_image, warped_mask = _warp_rect(
            tile, component_mask, rect_pts, long_len, short_len
        )
        spans = _split_spans(warped_image.shape[1])

        centroid = (float(xs.mean()), float(ys.mean()))
        chip_ids = []
        for c_idx, (x0, x1) in enumerate(spans):
            chip_id = f"tile_{stem}_s{s_idx:02d}_c{c_idx:02d}"
            chip, chip_mask = _make_chip(warped_image[:, x0:x1], warped_mask[:, x0:x1], chip_size)

            # Persist for inspection and keep the same arrays in memory.
            cv2.imwrite(str(chips_dir / f"{chip_id}.png"), chip)
            cv2.imwrite(str(masks_dir / f"{chip_id}.png"), chip_mask)
            chip_arrays.append(chip)
            mask_arrays.append(chip_mask)

            chip_rows.append(
                {
                    "chip_id": chip_id,
                    "stretch_id": stretch_id,
                    "score": None,
                    "bbox_cx": round(float(rect[0][0]), 3),
                    "bbox_cy": round(float(rect[0][1]), 3),
                    "bbox_w": round(float(long_len), 3),
                    "bbox_h": round(float(short_len), 3),
                    "bbox_angle": round(float(rect[2]), 3),
                    "chip_offset_px": int(x0),
                    "chip_len_px": int(x1 - x0),
                }
            )
            chip_ids.append(chip_id)

        stretch_infos.append(
            {
                "stretch_id": stretch_id,
                "area_px": int(comp_stats[comp_index, cv2.CC_STAT_AREA]),
                "centroid_x": centroid[0],
                "centroid_y": centroid[1],
                "rect_pts": rect_pts,
                "n_chips": len(spans),
                "mean_score": None,
                "min_score": None,
                "max_score": None,
                "needs_repaint": None,
                "chip_ids": chip_ids,
            }
        )

    # 3. Model scoring ----------------------------------------------------- #
    checkpoint = _resolve_checkpoint(args.checkpoint)
    model = PaintVisionModel.load(
        checkpoint,
        model_name_default=model_name_default,
        img_size_default=chip_size,
        device=args.device,
    )
    device_label = describe_device(next(model.parameters()).device)
    print(
        f"[model] {model.model_name} | checkpoint={checkpoint} | "
        f"device={device_label} | fallback={model.fallback_used}"
    )

    t1 = time.perf_counter()
    scores = np.asarray(
        model.predict(chip_arrays, mask_arrays, batch_size=BATCH_SIZE, device=args.device),
        dtype=np.float64,
    ).reshape(-1)
    predict_seconds = time.perf_counter() - t1
    if scores.shape[0] != len(chip_rows):
        print(
            f"error: model returned {scores.shape[0]} scores for {len(chip_rows)} chips",
            file=sys.stderr,
        )
        return 1
    if not np.all(np.isfinite(scores)):
        print("error: model produced non-finite scores", file=sys.stderr)
        return 1
    scores = np.clip(scores, 0.0, 100.0)

    for row, score in zip(chip_rows, scores):
        row["score"] = float(score)

    # 4. Per-stretch aggregation ------------------------------------------- #
    by_stretch = defaultdict(list)
    for row in chip_rows:
        by_stretch[row["stretch_id"]].append(float(row["score"]))

    stretch_rows = []
    for info in stretch_infos:
        values = np.asarray(by_stretch[info["stretch_id"]], dtype=np.float64)
        info["mean_score"] = float(values.mean())
        info["min_score"] = float(values.min())
        info["max_score"] = float(values.max())
        info["needs_repaint"] = bool(info["mean_score"] < threshold)
        stretch_rows.append(
            {
                "stretch_id": info["stretch_id"],
                "n_chips": int(values.size),
                "mean_score": info["mean_score"],
                "min_score": info["min_score"],
                "max_score": info["max_score"],
                "needs_repaint": info["needs_repaint"],
            }
        )

    # 5. Outputs ----------------------------------------------------------- #
    chip_csv = out_dir / f"{stem}_chip_scores.csv"
    with chip_csv.open("w", encoding="utf-8", newline="") as handle:
        fields = [
            "chip_id",
            "stretch_id",
            "score",
            "bbox_cx",
            "bbox_cy",
            "bbox_w",
            "bbox_h",
            "bbox_angle",
            "chip_offset_px",
            "chip_len_px",
        ]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in chip_rows:
            writer.writerow({**row, "score": f"{row['score']:.4f}"})

    stretch_csv = out_dir / f"{stem}_stretch_scores.csv"
    with stretch_csv.open("w", encoding="utf-8", newline="") as handle:
        fields = [
            "stretch_id",
            "n_chips",
            "mean_score",
            "min_score",
            "max_score",
            "needs_repaint",
        ]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in stretch_rows:
            writer.writerow(
                {
                    "stretch_id": row["stretch_id"],
                    "n_chips": row["n_chips"],
                    "mean_score": f"{row['mean_score']:.4f}",
                    "min_score": f"{row['min_score']:.4f}",
                    "max_score": f"{row['max_score']:.4f}",
                    "needs_repaint": row["needs_repaint"],
                }
            )

    overlay_path = out_dir / f"{stem}_scored_overlay.png"
    _render_overlay(tile, road_mask, stretch_infos, threshold, overlay_path)

    summary = {
        "tile": str(tile_path),
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "checkpoint": str(checkpoint),
        "model_name": model.model_name,
        "device": device_label,
        "fallback_used": bool(model.fallback_used),
        "geodeep": geodeep_stats,
        "predict_config": {
            "scale": scale,
            "min_stretch_px": min_stretch_px,
            "margin_px": margin_px,
            "decision_threshold": threshold,
            "chip_size": chip_size,
        },
        "n_stretches": len(stretch_rows),
        "n_chips": len(chip_rows),
        "stretch_scores": [
            {
                "stretch_id": row["stretch_id"],
                "n_chips": row["n_chips"],
                "mean_score": round(row["mean_score"], 4),
                "min_score": round(row["min_score"], 4),
                "max_score": round(row["max_score"], 4),
                "needs_repaint": row["needs_repaint"],
            }
            for row in stretch_rows
        ],
        "timing_seconds": {
            "geodeep": round(geodeep_seconds, 2),
            "predict": round(predict_seconds, 2),
        },
    }
    summary_path = out_dir / "tile_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    # 6. Stdout ------------------------------------------------------------ #
    print()
    header = f"{'stretch_id':<28} {'n_chips':>7} {'mean':>8} {'min':>8} {'max':>8} needs_repaint"
    print(header)
    print("-" * len(header))
    for row in stretch_rows:
        print(
            f"{row['stretch_id']:<28} {row['n_chips']:>7d} "
            f"{row['mean_score']:>8.1f} {row['min_score']:>8.1f} "
            f"{row['max_score']:>8.1f} {row['needs_repaint']}"
        )

    n_repaint = sum(1 for row in stretch_rows if row["needs_repaint"])
    print()
    print(f"chips     : {len(chip_rows)} -> {chips_dir}")
    print(f"chip csv  : {chip_csv}")
    print(f"stretch csv: {stretch_csv}")
    print(f"overlay   : {overlay_path}")
    print(f"summary   : {summary_path}")
    print(
        f"stretches: {len(stretch_rows)} scored | needs repaint: {n_repaint} "
        f"({100.0 * n_repaint / max(1, len(stretch_rows)):.0f}%)"
    )
    print(f"timing    : geodeep={geodeep_seconds:.1f}s | predict={predict_seconds:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
