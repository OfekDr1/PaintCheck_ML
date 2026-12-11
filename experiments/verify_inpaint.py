"""Verify inpainting quality per tag in <script>/out/final11/.

Usage: python verify_inpaint.py

For each tag: (A) recompute the adaptive paint gates on _no_paint inside the
road mask and report residual paint pixels and % of road; (B) measure Sobel
gradient continuity across the paint boundary (paint region vs a surrounding
ring) and report both means and their ratio; (C) write a 3-crop, 4x zoom
montage to verify/<tag>_inpaint_zoom.png.
"""
from pathlib import Path

import cv2
import numpy as np

BASE = Path(__file__).resolve().parent / "out"
FINAL = BASE / "final11"
OUT = BASE / "verify"
REPO = Path("/home/liran/Projects/PaintCheck_ML")
ORIGINALS = {
    "junction": REPO / "examples" / "10_input_junction_zoom19.png",
    "boulevard": REPO / "examples" / "17_input_boulevard_zoom20.png",
}
CROP = 96
ZOOM = 4


def find(tag, suffix, flags=cv2.IMREAD_COLOR):
    hits = sorted((FINAL / tag).glob("*" + suffix))
    return cv2.imread(str(hits[0]), flags) if hits else None


def pct(arr, p):
    return float(np.percentile(arr, p)) if arr.size else 0.0


def orig_thresholds(img, road):
    """Same adaptive gates as paint_final, derived from the ORIGINAL image road pixels."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    sat = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[:, :, 1]
    tophat = cv2.morphologyEx(
        gray, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))
    )
    on = road > 0
    g, t, s = gray[on], tophat[on], sat[on]
    if not g.size:
        return None
    g50, g99 = pct(g, 50), pct(g, 99)
    gray_thr = g50 + 0.35 * (g99 - g50)
    tophat_thr = max(12.0, 0.30 * pct(t, 90))
    sat_thr = pct(s, 90)
    raw = (tophat > tophat_thr) & (gray > gray_thr) & (sat < sat_thr) & on
    valid = (raw == 0).astype(np.float32)
    num = cv2.GaussianBlur(gray.astype(np.float32) * valid, (31, 31), 0)
    den = cv2.GaussianBlur(valid, (31, 31), 0)
    bg = num / np.maximum(den, 1e-3)
    bg[den < 0.05] = g50
    return dict(gray_thr=gray_thr, tophat_thr=tophat_thr, sat_thr=sat_thr, bg=bg)


def residual_mask(img, road, thr):
    """Apply the original-derived absolute thresholds to img inside road."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    sat = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[:, :, 1]
    tophat = cv2.morphologyEx(
        gray, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))
    )
    on = road > 0
    if not gray[on].size:
        return np.zeros_like(road)
    raw = (tophat > thr["tophat_thr"]) & (gray > thr["gray_thr"]) & (sat < thr["sat_thr"]) & on
    return ((raw & (gray > 1.15 * thr["bg"])) * 255).astype(np.uint8)


def sir(img):
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    h, w = img.shape[:2]
    patch = np.zeros((CROP, CROP, 3), np.uint8)
    y0, x0 = max(0, (h - CROP) // 2), max(0, (w - CROP) // 2)
    sub = img[y0:y0 + CROP, x0:x0 + CROP]
    patch[:sub.shape[0], :sub.shape[1]] = sub
    return cv2.resize(patch, None, fx=ZOOM, fy=ZOOM, interpolation=cv2.INTER_NEAREST)


def crops(img, paint):
    n, labels, stats, cents = cv2.connectedComponentsWithStats(
        (paint > 0).astype(np.uint8), connectivity=8
    )
    order = sorted(range(1, n), key=lambda i: stats[i, cv2.CC_STAT_AREA], reverse=True)[:3]
    h, w = img.shape[:2]
    tiles = []
    for idx, i in enumerate(order):
        cx, cy = int(cents[i][0]), int(cents[i][1])
        pad = CROP // 2
        y0, x0 = max(0, cy - pad), max(0, cx - pad)
        y1, x1 = min(h, y0 + CROP), min(w, x0 + CROP)
        patch = np.zeros((CROP, CROP, 3), np.uint8)
        sub = img[y0:y1, x0:x1]
        patch[:sub.shape[0], :sub.shape[1]] = sub
        patch = cv2.resize(patch, None, fx=ZOOM, fy=ZOOM, interpolation=cv2.INTER_NEAREST)
        cv2.putText(patch, f"crop{idx} paint={stats[i, cv2.CC_STAT_AREA]}",
                    (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 1, cv2.LINE_AA)
        tiles.append(patch)
    while len(tiles) < 3:
        tiles.append(sir(img[:CROP, :CROP].copy()))
    return np.hstack(tiles)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    tags = sorted(p.name for p in FINAL.iterdir() if p.is_dir()) if FINAL.is_dir() else []
    if not tags:
        print(f"no tags under {FINAL}")
        return
    for tag in tags:
        no_paint = find(tag, "_no_paint.png")
        paint = find(tag, "_paintmask.png", cv2.IMREAD_GRAYSCALE)
        road = find(tag, "_roadmask.png", cv2.IMREAD_GRAYSCALE)
        if no_paint is None or paint is None or road is None:
            print(f"{tag}: missing inputs, skipping")
            continue
        h, w = no_paint.shape[:2]
        if paint.shape[:2] != (h, w):
            paint = cv2.resize(paint, (w, h), interpolation=cv2.INTER_NEAREST)
        if road.shape[:2] != (h, w):
            road = cv2.resize(road, (w, h), interpolation=cv2.INTER_NEAREST)

        # (A) residual paint left on the road after inpainting, counted with
        # thresholds derived from the ORIGINAL image (not from _no_paint itself)
        orig_path = ORIGINALS.get(tag)
        if orig_path is None:
            print(f"{tag}: no original image mapping, skipping residual")
        else:
            orig = cv2.imread(str(orig_path), cv2.IMREAD_COLOR)
            if orig is None:
                print(f"{tag}: cannot read original {orig_path}, skipping residual")
            else:
                if orig.shape[:2] != (h, w):
                    orig = cv2.resize(orig, (w, h), interpolation=cv2.INTER_NEAREST)
                thr = orig_thresholds(orig, road)
                if thr is None:
                    print(f"{tag}: empty road mask, skipping residual")
                else:
                    res = residual_mask(no_paint, road, thr)
                    road_area = max(1, int((road > 0).sum()))
                    nres = int((res > 0).sum())
                    print(f"{tag}: residual {nres} px  "
                          f"({100.0 * nres / road_area:.3f}% of road)  "
                          f"[thresholds from original image: gray {thr['gray_thr']:.1f} "
                          f"tophat {thr['tophat_thr']:.1f} sat {thr['sat_thr']:.0f}]")

        # (B) gradient continuity across the paint boundary
        gray = cv2.cvtColor(no_paint, cv2.COLOR_BGR2GRAY).astype(np.float32)
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        grad = np.sqrt(gx * gx + gy * gy)
        pm = (paint > 0).astype(np.uint8)
        p3 = cv2.dilate(pm, np.ones((3, 3), np.uint8))
        ring = cv2.dilate(pm, np.ones((9, 9), np.uint8)) - p3
        gp = float(grad[p3 > 0].mean()) if (p3 > 0).any() else 0.0
        gr = float(grad[ring > 0].mean()) if (ring > 0).any() else 0.0
        ratio = gp / gr if gr > 1e-6 else 0.0
        print(f"{tag}: mean|G| paint {gp:.2f}  ring {gr:.2f}  ratio {ratio:.3f}")

        # (C) 3-crop 4x zoom evidence
        zoom = crops(no_paint, paint)
        outp = OUT / f"{tag}_inpaint_zoom.png"
        cv2.imwrite(str(outp), zoom)
        print(f"{tag}: wrote {outp}")


if __name__ == "__main__":
    main()
