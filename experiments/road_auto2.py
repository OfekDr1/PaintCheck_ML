"""Auto-scale road extraction with the GeoDeep ONNX segmenter + cleanup chain.

Usage:
    python road_auto2.py <image> <outdir>

Tries several upscale factors, scores each candidate mask by coverage and
component quality, keeps the best, cleans it (vegetation/bright gates, open,
close, hole fill, component prune, thin-spur removal, median), then writes
<stem>_roadmask.png (0/255) and <stem>_roads_only.png (input pixels on road).
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download

REPO_ROOT = "/home/liran/Projects/PaintCheck_ML"
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
import road_geodeep as rg  # noqa: E402  (read-only import of the repo module)

SCALES = [0.5, 0.75, 1.0, 1.5]
SMALL_PX = 2000


def odd(v, lo=3):
    v = int(round(v))
    v = max(v, lo)
    return v if v % 2 else v + 1


def load_session():
    model = hf_hub_download(rg.MODEL_REPO, rg.MODEL_FILE, repo_type="dataset")
    so = ort.SessionOptions()
    so.intra_op_num_threads = 0
    return ort.InferenceSession(model, so, providers=["CPUExecutionProvider"])


def metrics(mask):
    """(coverage %, small-component %, ncomp) of a 0/255 mask."""
    m = (mask > 0).astype(np.uint8)
    area = int(m.sum())
    if area == 0:
        return 0.0, 0.0, 0
    n, _, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    small = float(np.sum(stats[1:, cv2.CC_STAT_AREA] < SMALL_PX))
    return 100.0 * area / m.size, 100.0 * small / area, n - 1


def score_mask(mask):
    if not (mask > 0).any():
        return -1.0
    cov, small, ncomp = metrics(mask)
    return cov * (1.0 - small / 100.0) / (1.0 + ncomp / 100.0)


def extract(img, scale, sess):
    """Segment at `scale`, return the mask back at the input size."""
    if scale == 1.0:
        up = img
    else:
        up = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    big = rg.segment(sess, up)
    if big.shape[:2] != img.shape[:2]:
        big = cv2.resize(big, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
    return big


def fill_holes(mask, cap):
    """Fill enclosed background islands smaller than cap (border 4-conn)."""
    h, w = mask.shape
    bgm = (mask == 0).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(bgm, connectivity=4)
    out = mask.copy()
    for i in range(1, n):
        x, y, ww, hh, area = stats[i]
        border = x == 0 or y == 0 or x + ww >= w or y + hh >= h
        if not border and area < cap:
            out[labels == i] = 255
    return out


def prune(mask, min_area):
    n, labels, stats, _ = cv2.connectedComponentsWithStats(
        (mask > 0).astype(np.uint8), connectivity=8
    )
    out = np.zeros_like(mask)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            out[labels == i] = 255
    return out


def drop_thin(mask, min_thick):
    """Remove components whose max distance-to-edge stays below min_thick."""
    m = (mask > 0).astype(np.uint8)
    dist = cv2.distanceTransform(m, cv2.DIST_L2, 5)
    n, labels, _, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    out = np.zeros_like(mask)
    for i in range(1, n):
        sel = labels == i
        if dist[sel].max() >= min_thick:
            out[sel] = 255
    return out


def post_chain(mask, img, diag):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    hue, sat = hsv[:, :, 0], hsv[:, :, 1]
    m = mask.copy()
    # (a) vegetation / over-saturated gate
    veg = (hue >= 35) & (hue <= 85) & (sat >= 70)
    m[veg | (sat >= 110)] = 0
    # (b) bright gate (bright background vs bright road)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    bg = cv2.GaussianBlur(gray, (odd(0.026 * diag, 15),) * 2, 0)
    m[(bg > 135) & (gray > 125)] = 0
    # (c) open, (d) close
    m = cv2.morphologyEx(
        m, cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (odd(0.003 * diag),) * 2),
    )
    m = cv2.morphologyEx(
        m, cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (odd(0.006 * diag),) * 2),
    )
    # (e) hole fill, (f) prune small comps, (g) thin spurs
    m = fill_holes(m, cap=0.0025 * diag * diag)
    m = prune(m, min_area=(0.01 * diag) ** 2)
    m = drop_thin(m, min_thick=0.0035 * diag)
    # (h) median
    m = cv2.medianBlur(m, 3)
    return m


def main():
    if len(sys.argv) != 3:
        sys.exit("usage: python road_auto2.py <image> <outdir>")
    img_path = Path(sys.argv[1])
    outdir = Path(sys.argv[2])
    outdir.mkdir(parents=True, exist_ok=True)

    img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
    if img is None:
        sys.exit(f"cannot read {img_path}")

    sess = load_session()
    best = None
    for sc in SCALES:
        mask = extract(img, sc, sess)
        if not (mask > 0).any():
            print(f"scale {sc:<4}: EMPTY mask, score -1")
            continue
        cov, small, ncomp = metrics(mask)
        sc_val = score_mask(mask)
        print(
            f"scale {sc:<4}: cov {cov:6.2f}%  ncomp {ncomp:5d}  "
            f"small {small:6.2f}%  score {sc_val:7.3f}"
        )
        if best is None or sc_val > best[0]:
            best = (sc_val, sc, mask)

    if best is None:
        sys.exit("no candidate produced a road mask")

    _, scale, mask = best
    h, w = mask.shape[:2]
    diag = float(np.hypot(h, w))
    m = post_chain(mask, img, diag)

    cov, small, ncomp = metrics(m)
    cv2.imwrite(str(outdir / f"{img_path.stem}_roadmask.png"), m)
    roads = cv2.bitwise_and(img, img, mask=m)
    cv2.imwrite(str(outdir / f"{img_path.stem}_roads_only.png"), roads)
    print(f"chosen scale: {scale}  cov {cov:.2f}%  ncomp {ncomp}  small {small:.2f}%")


if __name__ == "__main__":
    main()
