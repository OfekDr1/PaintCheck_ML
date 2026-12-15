"""GeoDeep ONNX road segmentation as importable, pure functions.

Library form of the former root-level ``road_geodeep.py`` script: same model,
same tiling, same masking and cleanup logic, but no CLI and no file I/O.

Pipeline used by :func:`extract_roads`:

    upscale (optional) -> segment (overlapping 512px tiles) -> clean_mask
    -> resize mask back to the original size

Nothing is downloaded at import time; the ONNX weights are fetched (from the
Hugging Face cache when present) only when :func:`download_weights` or
:func:`load_session` is called. ``onnxruntime`` and ``huggingface_hub`` are
imported lazily inside those helpers so the rest of the package stays usable
without them.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional, Tuple

import cv2
import numpy as np

__all__ = [
    "MODEL_FILE",
    "MODEL_REPO",
    "TILE",
    "STRIDE",
    "THRESH",
    "PAD",
    "MIN_ELONG",
    "MAX_FILL",
    "VEG_H_MIN",
    "VEG_H_MAX",
    "VEG_S_MIN",
    "NOISE_S_MAX",
    "OPEN_KERNEL",
    "CLOSE_KERNEL",
    "HOLE_MAX_PX",
    "MIN_COMPONENT_PX",
    "download_weights",
    "load_session",
    "segment",
    "filter_road_blobs",
    "clean_mask",
    "extract_roads",
]

# --- model / tiling -------------------------------------------------------
MODEL_REPO = "UAV4GEO/GeoDeep-Models"  # HF dataset repo hosting the ONNX file
MODEL_FILE = "road_segmentation_model_with_metadata_26_10_22.onnx"  # weights filename
TILE = 512  # model input tile size (px), fixed by the checkpoint
STRIDE = int(TILE * 0.85)  # 15% tile overlap, per the model's own metadata
THRESH = 0.5  # seg_thresh: road class probability cutoff, per model metadata
PAD = TILE  # reflect-pad so every image pixel is covered by at least one tile

# --- road-shape / colour cleanup -----------------------------------------
MIN_ELONG = 3.0  # bbox length/width a road component must have ...
MAX_FILL = 0.40  # ... unless it is at most this solid (compact blobs are dropped)
VEG_H_MIN, VEG_H_MAX = 35, 85  # OpenCV hue range of green vegetation (hazy park grass ~50-60 S; asphalt hue 85-98 stays outside)
VEG_S_MIN = 70  # saturation needed to count as vegetation
NOISE_S_MAX = 110  # mask pixels more saturated than this are not road
OPEN_KERNEL = 5  # px, morphological opening to shave edge teeth/spurs
CLOSE_KERNEL = 9  # px, morphological closing to fill pinholes
HOLE_MAX_PX = 10000  # fill enclosed black islands smaller than this
MIN_COMPONENT_PX = 300  # drop isolated mask components smaller than this


def download_weights() -> Path:
    """Return the local path of the GeoDeep ONNX weights, downloading if needed.

    Uses :func:`huggingface_hub.hf_hub_download` against the dataset repo
    ``UAV4GEO/GeoDeep-Models``; a previously cached download is reused.
    """
    from huggingface_hub import hf_hub_download  # lazy: no network at import time

    return Path(hf_hub_download(repo_id=MODEL_REPO, filename=MODEL_FILE, repo_type="dataset"))


def load_session(weights: Optional[Path] = None) -> Any:
    """Build a CPU :class:`onnxruntime.InferenceSession` for the GeoDeep model.

    ``weights`` may point at an existing ONNX file; when omitted the cached
    download from :func:`download_weights` is used.
    """
    import onnxruntime as ort  # lazy: keeps module import cheap

    if weights is None:
        weights = download_weights()
    return ort.InferenceSession(str(weights), providers=["CPUExecutionProvider"])


def segment(sess: Any, img_s: np.ndarray) -> np.ndarray:
    """Tile img_s through the segmenter; return the 0/255 road mask at img_s size."""
    h, w = img_s.shape[:2]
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
    return ((road_prob >= THRESH) * 255).astype(np.uint8)


def filter_road_blobs(mask: np.ndarray) -> Tuple[np.ndarray, int]:
    """Drop mask components that are compact AND solid (not road-shaped).

    Returns ``(cleaned_mask, n_dropped)``.
    """
    num, labels, stats, _ = cv2.connectedComponentsWithStats((mask > 0).astype("uint8"), connectivity=8)
    clean = np.zeros_like(mask)
    dropped = 0
    for i in range(1, num):
        x, y, w, h, area = stats[i]
        elong = max(w, h) / max(1, min(w, h))
        fill = area / float(w * h)
        if elong >= MIN_ELONG or fill <= MAX_FILL or area >= 1500:
            clean[labels == i] = 255
        else:
            dropped += 1
    return clean, dropped


def clean_mask(road: np.ndarray, bgr: np.ndarray) -> Tuple[np.ndarray, dict]:
    """Run the cleanup chain on a 0/255 mask at bgr's size; return (mask, stats)."""
    road, blobs_dropped = filter_road_blobs(road)

    # Color gate: roads are asphalt-like; remove vegetation-colored or strongly
    # saturated pixels (green park, colored rooftops, dirt) from the mask.
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    Hc, Sc = hsv[..., 0], hsv[..., 1]
    junk_color = (((Hc >= VEG_H_MIN) & (Hc <= VEG_H_MAX)) & (Sc >= VEG_S_MIN)) | (Sc >= NOISE_S_MAX)
    color_gated = int(((road > 0) & junk_color).sum())
    road[(road > 0) & junk_color] = 0

    # Bright-surface gate: wide bright surfaces (roofs, parking concrete, plazas, dirt) are not asphalt; paint survives because its neighborhood stays dark. Cutoffs measured: asphalt core bg p95=125/p99=140; dirt path bg~140; bright roofs/plazas bg~154-160.
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    bg = cv2.GaussianBlur(gray, (51, 51), 0)
    bright = (bg > 135) & (gray > 125)
    road[bright] = 0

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

    stats = {"blobs_dropped": blobs_dropped, "color_gated": color_gated, "bright_gated": int(bright.sum()), "holes_filled": holes_filled, "pruned": pruned}
    return road, stats


def extract_roads(
    image_bgr: np.ndarray,
    scale: float = 1.25,
    sess: Any = None,
) -> Tuple[np.ndarray, dict]:
    """Full road-extraction chain at image_bgr's resolution.

    The image is upscaled by ``scale`` (cubic) to match the model's ~21 cm/px
    training GSD, segmented tile-wise, cleaned, and the mask is resized back to
    the original size with nearest-neighbour interpolation.

    Parameters
    ----------
    image_bgr:
        HxWx3 uint8 BGR image.
    scale:
        Upscale factor (1.25 for ~16 cm/px zoom-19 imagery, 2.0 for ~40 cm/px
        zoom-18). ``1.0`` skips resizing entirely.
    sess:
        Optional pre-built ``onnxruntime.InferenceSession``; when ``None`` the
        model is loaded (and downloaded if not cached) on demand.

    Returns
    -------
    (mask, stats)
        ``mask`` is a uint8 {0, 255} array of the original image size.
        ``stats`` holds ``road_px``, ``coverage_pct``, ``scale`` and every
        cleanup counter (``blobs_dropped``, ``color_gated``, ``bright_gated``,
        ``holes_filled``, ``pruned``).
    """
    if image_bgr is None or image_bgr.ndim != 3:
        raise ValueError("image_bgr must be an HxWx3 BGR image")
    h0, w0 = image_bgr.shape[:2]
    if sess is None:
        sess = load_session()

    if scale != 1.0:
        img_s = cv2.resize(image_bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    else:
        img_s = image_bgr

    road = segment(sess, img_s)
    road, cleanup = clean_mask(road, img_s)

    if scale != 1.0:
        mask = cv2.resize(road, (w0, h0), interpolation=cv2.INTER_NEAREST)
    else:
        mask = road

    road_px = int((mask > 0).sum())
    stats = {
        "road_px": road_px,
        "coverage_pct": 100.0 * road_px / float(h0 * w0),
        "scale": float(scale),
        "image_h": int(h0),
        "image_w": int(w0),
    }
    stats.update(cleanup)
    return mask, stats
