"""Stage-by-stage diagnosis of paint_final.py (inline reimplementation, no imports from it)."""
import sys
from pathlib import Path
import cv2
import numpy as np

OUT = Path(__file__).resolve().parent / "out" / "diag2"
FINAL6 = Path(__file__).resolve().parent / "out" / "final6"
EX = Path.home() / "Projects" / "PaintCheck_ML" / "examples"

CASES = [
    ("junction", "10_input_junction_zoom19", (700, 300, 1000, 600)),
    ("boulevard", "17_input_boulevard_zoom20", (950, 350, 1250, 650)),
]


def odd(v, lo=3):
    v = int(round(v))
    v = max(v, lo)
    return v if v % 2 else v + 1


def pct(arr, p):
    return float(np.percentile(arr, p)) if arr.size else 0.0


def comp_stats(mask):
    return cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8), connectivity=8)


def drop_small(mask, min_area):
    n, labels, stats, _ = comp_stats(mask)
    out = np.zeros_like(mask)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            out[labels == i] = 255
    return out


def drop_cars(mask, diag):
    n, labels, stats, _ = comp_stats(mask)
    out = np.zeros_like(mask)
    amin = max(300.0, (0.012 * diag) ** 2)
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        aspect = max(w, h) / max(1, min(w, h))
        fill = area / float(w * h)
        if area < amin and aspect < 2.2 and fill > 0.5:
            continue
        out[labels == i] = 255
    return out


def hysteresis(strong, weak):
    seed = strong > 0
    n, labels, _, _ = comp_stats(cv2.bitwise_or(strong, weak))
    keep = np.zeros_like(strong)
    if n <= 1:
        return keep
    for i in np.unique(labels[seed]):
        if i != 0:
            keep[labels == i] = 255
    return keep


def edge_filter(mask, band):
    n, labels, stats, _ = comp_stats(mask)
    out = np.zeros_like(mask)
    for i in range(1, n):
        area = stats[i, cv2.CC_STAT_AREA]
        sel = labels == i
        band_mean = float(band[sel].mean()) if band[sel].size else 0.0
        if area < 2000 and band_mean > 0.7:
            continue
        out[sel] = 255
    return out


def shape_prior(mask, diag):
    m = (mask > 0).astype(np.uint8)
    dist = cv2.distanceTransform(m, cv2.DIST_L2, 5)
    n, labels, stats, _ = comp_stats(mask)
    out = np.zeros_like(mask)
    max_area = 0.002 * diag * diag
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        sel = labels == i
        aspect = max(w, h) / max(1, min(w, h))
        fill = area / float(w * h)
        maxd = float(dist[sel].max())
        if (aspect < 2.5 and fill > 0.40 and area < max_area) or maxd > 0.008 * diag:
            continue
        if fill > 0.70 and maxd > 0.0025 * diag:
            continue
        out[sel] = 255
    return out


def run(tag, stem, crop):
    img = cv2.imread(str(EX / f"{stem}.png"), cv2.IMREAD_COLOR)
    road = cv2.imread(str(FINAL6 / tag / f"{stem}_roadmask.png"), cv2.IMREAD_GRAYSCALE)
    if img is None or road is None:
        sys.exit(f"cannot read {stem}")
    if road.shape[:2] != img.shape[:2]:
        road = cv2.resize(road, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
    assert road.shape[:2] == img.shape[:2]

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    sat = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[:, :, 1]
    h, w = gray.shape
    diag = float(np.hypot(h, w))
    tophat = cv2.morphologyEx(
        gray, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))
    )
    on = road > 0
    g, t, s = gray[on], tophat[on], sat[on]
    gray_p50, gray_p99 = pct(g, 50), pct(g, 99)
    top_p90 = pct(t, 90)
    sat_p90, sat_p95 = pct(s, 90), pct(s, 95)

    gray_thr = gray_p50 + 0.35 * (gray_p99 - gray_p50)
    tophat_thr = max(12.0, 0.30 * top_p90)
    sat_thr = sat_p90

    print(f"\n=== {tag} ({stem}) img={w}x{h} diag={diag:.1f}")
    print(f"  pcts: gray p50={gray_p50:.1f} p99={gray_p99:.1f} | tophat p90={top_p90:.1f} | sat p90={sat_p90:.0f} p95={sat_p95:.0f}")
    print(f"  thr : gray={gray_thr:.1f} tophat={tophat_thr:.1f} sat={sat_thr:.0f}")

    # S1 strong_raw
    S1 = ((tophat > tophat_thr) & (gray > gray_thr) & (sat < sat_thr) & on).astype(np.uint8) * 255
    # masked background model
    valid = (S1 == 0).astype(np.float32)
    num = cv2.GaussianBlur(gray.astype(np.float32) * valid, (31, 31), 0)
    den = cv2.GaussianBlur(valid, (31, 31), 0)
    bg = num / np.maximum(den, 1e-3)
    bg[den < 0.05] = gray_p50
    S2 = (S1 > 0) & (gray > 1.15 * bg)
    S2 = S2.astype(np.uint8) * 255

    S3 = drop_small(S2, max(8, int(2e-6 * diag * diag)))
    S4 = drop_cars(S3, diag)

    band = on & ~cv2.erode(
        road, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (odd(0.004 * diag),) * 2)
    ).astype(bool)
    weak_raw = (
        (tophat > max(8.0, 0.55 * tophat_thr))
        & (gray > gray_p50 + 0.15 * (gray_p99 - gray_p50))
        & (sat < sat_p95)
        & on
        & ~band
    )
    weak = (weak_raw & (gray > 1.10 * bg)).astype(np.uint8) * 255

    S5 = hysteresis(S4, weak)
    S6 = edge_filter(S5, band)
    S7 = shape_prior(S6, diag)

    stages = [("S1", S1), ("S2", S2), ("S3", S3), ("S4", S4), ("S5", S5), ("S6", S6), ("S7", S7)]
    counts = {k: int((m > 0).sum()) for k, m in stages}
    print("  counts: " + "  ".join(f"{k}={v}" for k, v in counts.items()) +
          f"  | weak={int((weak > 0).sum())}")

    # montage S2..S7
    x0, y0, x1, y1 = crop
    tiles = []
    for k, m in stages[1:]:
        c = cv2.cvtColor(m[y0:y1, x0:x1], cv2.COLOR_GRAY2BGR)
        c = cv2.resize(c, None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST)
        cv2.putText(c, k, (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
        tiles.append(c)
    mont = np.hstack(tiles)
    p = OUT / f"{tag}_stages.png"
    cv2.imwrite(str(p), mont)
    print(f"  montage: {p}")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for tag, stem, crop in CASES:
        run(tag, stem, crop)


if __name__ == "__main__":
    main()
