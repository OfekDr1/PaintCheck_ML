"""Paint detection on the road surface + inpainting.

Usage:
    python paint_final.py <image> <outdir> [--inpaint lama|telea]

Runs road_auto2.py for the road mask, finds painted markings with adaptive
gates (grayscale tophat + local background), cleans the artifacts, inpaints
with LaMa (default) or TELEA, and writes _paintmask, _paint_overlay,
_paint_only and _no_paint.
"""
import argparse
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
ROAD_SCRIPT = SCRIPT_DIR / "road_auto2.py"
CYAN = (255, 255, 0)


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


def has_shadow(comp_mask, gray, road_p50):
    comp = (comp_mask > 0).astype(np.uint8)
    ring = cv2.dilate(comp, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) - comp
    vals = gray[ring > 0]
    if not vals.size:
        return False
    return float(np.percentile(vals, 10)) < road_p50 - 25


def carve_paint(comp_mask_u8, strong_u8, diag, gray, road_p50):
    """Keep the paint-like sub-blobs of a comp that would otherwise be dropped."""
    comp = (comp_mask_u8 > 0).astype(np.uint8)
    sub = cv2.bitwise_and(comp, (strong_u8 > 0).astype(np.uint8))
    out = np.zeros_like(comp, dtype=np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(sub, connectivity=8)
    if n <= 1:
        return out
    dist = cv2.distanceTransform(sub, cv2.DIST_L2, 5)
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        sel = labels == i
        aspect = max(w, h) / max(1, min(w, h))
        maxd = float(dist[sel].max()) if area else 0.0
        if area < 3:
            continue
        if (maxd <= 0.003 * diag or aspect > 4.0) and not has_shadow(
            sel, gray, road_p50
        ):
            out[sel] = 255
    return out


def drop_cars(mask, diag, gray, road_p50, strong):
    n, labels, stats, _ = comp_stats(mask)
    out = np.zeros_like(mask)
    carved = 0
    amin = max(300.0, (0.012 * diag) ** 2)
    CAR_MIN = 150
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        aspect = max(w, h) / max(1, min(w, h))
        fill = area / float(w * h)
        if (
            CAR_MIN <= area < amin
            and aspect < 2.2
            and fill > 0.5
            and has_shadow(labels == i, gray, road_p50)
        ):
            rec = carve_paint(
                (labels == i).astype(np.uint8), strong, diag, gray, road_p50
            )
            out |= rec
            carved += int((rec > 0).sum())
            continue
        out[labels == i] = 255
    return out, carved


def vehicle_veto(mask, gray, road_p50, diag, gray_p85, strong):
    n, labels, stats, _ = comp_stats(mask)
    dist = cv2.distanceTransform((mask > 0).astype(np.uint8), cv2.DIST_L2, 5)
    out = mask.copy()
    examined = dropped = thin_exam = thin_dropped = carved = 0
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        sel = labels == i
        fill = area / float(max(1, w * h))
        maxd = float(dist[sel].max()) if area else 0.0
        if fill > 0.45 and maxd > 0.0025 * diag:
            examined += 1
            if has_shadow(sel, gray, road_p50):
                out[sel] = 0
                rec = carve_paint(sel.astype(np.uint8), strong, diag, gray, road_p50)
                out |= rec
                carved += int((rec > 0).sum())
                dropped += 1
                continue
        if area < 800:
            thin_exam += 1
            comp = (sel > 0).astype(np.uint8)
            ring = cv2.dilate(
                comp, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            ) - comp
            vals = gray[ring > 0]
            if vals.size:
                r10 = float(np.percentile(vals, 10))
                r90 = float(np.percentile(vals, 90))
                if r10 < road_p50 - 25 and r90 > gray_p85:
                    out[sel] = 0
                    rec = carve_paint(sel.astype(np.uint8), strong, diag, gray, road_p50)
                    out |= rec
                    carved += int((rec > 0).sum())
                    thin_dropped += 1
    return out, examined, dropped, thin_exam, thin_dropped, carved


def hysteresis(strong, weak, diag):
    seed = strong > 0
    union = cv2.bitwise_or(strong, weak)
    n, labels, stats, _ = comp_stats(union)
    dist = cv2.distanceTransform((union > 0).astype(np.uint8), cv2.DIST_L2, 5)
    keep = np.zeros_like(strong)
    if n <= 1:
        return keep, 0
    keep_ids = set(np.unique(labels[seed]).tolist())
    weak_kept = 0
    for i in range(1, n):
        if i in keep_ids:
            keep[labels == i] = 255
            continue
        x, y, w, h, area = stats[i]
        sel = labels == i
        aspect = max(w, h) / max(1, min(w, h))
        fill = area / float(w * h)
        maxd = float(dist[sel].max()) if area else 0.0
        if aspect > 4.0 or (fill < 0.5 and maxd < 0.003 * diag):
            keep[sel] = 255
            weak_kept += 1
    return keep, weak_kept


def edge_filter(mask, band, diag):
    n, labels, stats, _ = comp_stats(mask)
    out = np.zeros_like(mask)
    for i in range(1, n):
        area = stats[i, cv2.CC_STAT_AREA]
        sel = labels == i
        band_mean = float(band[sel].mean()) if band[sel].size else 0.0
        if area < 0.001 * diag * diag and band_mean > 0.95:
            continue
        out[sel] = 255
    return out


def curb_band_filter(mask, band, diag):
    n, labels, stats, _ = comp_stats(mask)
    dist = cv2.distanceTransform((mask > 0).astype(np.uint8), cv2.DIST_L2, 5)
    out = np.zeros_like(mask)
    dropped = px = 0
    for i in range(1, n):
        area = stats[i, cv2.CC_STAT_AREA]
        sel = labels == i
        band_mean = float(band[sel].mean()) if band[sel].size else 0.0
        maxd = float(dist[sel].max()) if area else 0.0
        if band_mean > 0.5 and maxd > 0.0022 * diag:
            dropped += 1
            px += int(area)
            continue
        out[sel] = 255
    return out, dropped, px


def shape_prior(mask, diag, gray, road_p50, strong):
    m = (mask > 0).astype(np.uint8)
    dist = cv2.distanceTransform(m, cv2.DIST_L2, 5)
    n, labels, stats, _ = comp_stats(mask)
    out = np.zeros_like(mask)
    carved = 0
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        sel = labels == i
        aspect = max(w, h) / max(1, min(w, h))
        fill = area / float(w * h)
        maxd = float(dist[sel].max())
        drop = False
        if (
            aspect < 2.5
            and fill > 0.40
            and 150 < area < 600
            and has_shadow(sel, gray, road_p50)
        ):
            drop = True
        elif maxd > 0.008 * diag:
            drop = True
        elif fill > 0.70 and maxd > 0.0025 * diag and aspect < 4.0:
            drop = True
        if drop:
            rec = carve_paint(sel.astype(np.uint8), strong, diag, gray, road_p50)
            out |= rec
            carved += int((rec > 0).sum())
            continue
        out[sel] = 255
    return out, carved


def run_road(img_path, outdir):
    subprocess.run(
        [sys.executable, str(ROAD_SCRIPT), str(img_path), str(outdir)], check=True
    )
    stem = Path(img_path).stem
    return outdir / f"{stem}_roadmask.png", outdir / f"{stem}_roads_only.png"


def gates(img, road, gray_pct=85.0):
    """Return (strong, weak, thresholds dict) from the adaptive gates."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    sat = hsv[:, :, 1]
    h, w = gray.shape
    diag = float(np.hypot(h, w))

    tophat = cv2.morphologyEx(
        gray, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))
    )
    on = road > 0
    g = gray[on]
    t = tophat[on]
    s = sat[on]
    gray_p50, gray_p90, gray_p99 = pct(g, 50), pct(g, 90), pct(g, 99)
    top_p75, top_p90 = pct(t, 75), pct(t, 90)
    sat_p60, sat_p85, sat_p90, sat_p95 = pct(s, 60), pct(s, 85), pct(s, 90), pct(s, 95)
    sat_p97 = pct(s, 97)

    gray_thr = pct(gray[road > 0], gray_pct)
    tophat_thr = max(7.0, 0.15 * top_p90)
    sat_thr = sat_p95

    strong_raw = (tophat > tophat_thr) & (gray > gray_thr) & (sat < sat_thr) & on

    valid = (strong_raw == 0).astype(np.float32)
    num = cv2.GaussianBlur(gray.astype(np.float32) * valid, (31, 31), 0)
    den = cv2.GaussianBlur(valid, (31, 31), 0)
    bg = num / np.maximum(den, 1e-3)
    bg[den < 0.05] = gray_p50
    strong = strong_raw & (gray > 1.10 * bg)

    # --- Path B: bright-surface paint path -------------------------------
    # White paint on bright concrete fails the ratio gate above. Thin/elongated
    # thin-bodied shapes with strong local contrast are paint, fat compact
    # blobs are cars, wide bodies are puddles/queues.
    p70_gray = np.percentile(gray[road > 0], 70)
    bright_zone = bg > p70_gray
    candB = (
        (tophat > max(8.0, 0.35 * tophat_thr))
        & (gray > p70_gray)
        & (sat < sat_thr)
        & (road > 0)
        & bright_zone
        & (gray > 1.005 * bg)
    )
    keptB = np.zeros_like(strong)
    nB, lblB, stB, _ = cv2.connectedComponentsWithStats(
        candB.astype(np.uint8), connectivity=8
    )
    kept_comps = 0
    for i in range(1, nB):
        bw, bh = stB[i, cv2.CC_STAT_WIDTH], stB[i, cv2.CC_STAT_HEIGHT]
        area = stB[i, cv2.CC_STAT_AREA]
        aspect = max(bw, bh) / max(1, min(bw, bh))
        fill = area / float(max(1, bw * bh))
        if (
            (aspect > 3.0 or area > 0.0002 * diag * diag)
            and fill < 0.95
        ):
            keptB[lblB == i] = True
            kept_comps += 1
    strong = strong | keptB

    band = on & ~cv2.erode(
        road, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (odd(0.004 * diag),) * 2)
    ).astype(bool)
    weak_raw = (
        (tophat > max(6.0, 0.45 * tophat_thr))
        & (gray > gray_p50 + 0.10 * (gray_p99 - gray_p50))
        & (sat < sat_p97)
        & on
        & ~band
    )
    weak = weak_raw & (gray > 1.05 * bg)

    thr = dict(
        gray_p50=gray_p50, gray_p90=gray_p90, gray_p99=gray_p99,
        top_p75=top_p75, top_p90=top_p90,
        sat_p60=sat_p60, sat_p85=sat_p85, sat_p90=sat_p90, sat_p95=sat_p95,
        gray_thr=gray_thr, tophat_thr=tophat_thr, sat_thr=sat_thr,
        diag=diag, band=band, valid=valid,
        pathB=dict(cand=int(candB.sum()), comps=kept_comps, px=int(keptB.sum())),
    )
    return strong.astype(np.uint8) * 255, weak.astype(np.uint8) * 255, thr


def inpaint(img, mask, method):
    h, w = img.shape[:2]
    if method == "lama":
        try:
            from PIL import Image
            from simple_lama_inpainting import SimpleLama

            lama = SimpleLama()
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            out = np.array(lama(Image.fromarray(rgb), Image.fromarray(mask)))[..., :3]
            if out.shape[:2] != (h, w):
                out = cv2.resize(out, (w, h), interpolation=cv2.INTER_LINEAR)
            return cv2.cvtColor(out, cv2.COLOR_RGB2BGR), "lama"
        except Exception as exc:  # noqa: BLE001
            print(f"[paint_final] LaMa unavailable/failed ({exc}); using TELEA r5")
    out = cv2.inpaint(img, mask, 5, cv2.INPAINT_TELEA)
    return out, "telea (r=5)"


def redetect(img, road, thr, valid):
    """Re-apply the pass-1 strong gates to img, keeping bg validity from the original."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    sat = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[:, :, 1]
    tophat = cv2.morphologyEx(
        gray, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))
    )
    num = cv2.GaussianBlur(gray.astype(np.float32) * valid, (31, 31), 0)
    den = cv2.GaussianBlur(valid, (31, 31), 0)
    bg = num / np.maximum(den, 1e-3)
    bg[den < 0.05] = thr["gray_p50"]
    m = (
        (tophat > thr["tophat_thr"])
        & (gray > thr["gray_thr"])
        & (sat < thr["sat_thr"])
        & (gray > 1.10 * bg)
        & (road > 0)
    )
    return m.astype(np.uint8) * 255


def precision_trim(paint, support):
    """Precision pass: drop comps barely supported by the confident core, cap halos."""
    n, labels, stats, _ = comp_stats(paint)
    sup = support > 0
    keep = np.zeros_like(paint)
    dropped_c = dropped_px = 0
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        sel = labels == i
        frac = int((sel & sup).sum()) / float(max(1, area))
        aspect = max(w, h) / float(max(1, min(w, h)))
        fill = area / float(max(1, w * h))
        if frac < 0.25 and not (aspect > 6.0 or fill < 0.35):
            dropped_c += 1
            dropped_px += int(area)
            continue
        keep[sel] = 255
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    halo = support.astype(bool) | (cv2.dilate(support, k3) > 0)
    out = cv2.bitwise_and(keep, halo.astype(np.uint8) * 255)
    halo_trimmed = int((keep > 0).sum()) - int((out > 0).sum())
    return out, dropped_c, dropped_px, halo_trimmed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("outdir")
    ap.add_argument("--inpaint", choices=["lama", "telea"], default="lama")
    ap.add_argument("--gray-pct", type=float, default=85.0)
    args = ap.parse_args()

    img_path = Path(args.image)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    stem = img_path.stem

    mask_path, roads_path = run_road(img_path, outdir)
    img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
    road = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if img is None or road is None:
        sys.exit("cannot read image or road mask")
    if road.shape[:2] != img.shape[:2]:
        road = cv2.resize(road, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
    assert road.shape[:2] == img.shape[:2]

    strong, weak, thr = gates(img, road, args.gray_pct)
    diag = thr["diag"]
    print(f"gates: gray p50/p90/p99 = {thr['gray_p50']:.1f}/{thr['gray_p90']:.1f}/{thr['gray_p99']:.1f}")
    print(f"gates: tophat p75/p90 = {thr['top_p75']:.1f}/{thr['top_p90']:.1f}")
    print(f"gates: sat p60/p85/p90/p95 = {thr['sat_p60']:.0f}/{thr['sat_p85']:.0f}/"
          f"{thr['sat_p90']:.0f}/{thr['sat_p95']:.0f}")
    print(f"thr: gray_p{args.gray_pct:g} {thr['gray_thr']:.1f}  tophat {thr['tophat_thr']:.1f}  "
          f"sat_p95 {thr['sat_thr']:.0f}")
    print(f"strong_raw+local: {int((strong > 0).sum())} px  weak: {int((weak > 0).sum())} px")

    strong = drop_small(strong, max(4, int(2e-6 * diag * diag)))
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    strong, car_carved = drop_cars(strong, diag, gray, thr["gray_p50"], strong)
    print(f"after min-area+car filter: {int((strong > 0).sum())} px")

    paint, w_kept = hysteresis(strong, weak, diag)
    support = strong  # confident core after gates + car filter (input to hysteresis)
    print(f"hysteresis: weak-only comps kept (line-like): {w_kept}")
    paint = edge_filter(paint, thr["band"], diag)
    paint, c_drop, c_px = curb_band_filter(paint, thr["band"], diag)
    print(f"curb band: dropped {c_drop} comps / {c_px} px")
    paint, shape_carved = shape_prior(paint, diag, gray, thr["gray_p50"], strong)
    print(f"after hysteresis+edge+shape: {int((paint > 0).sum())} px")
    paint, v_exam, v_drop, v_thin_exam, v_thin_drop, v_carved = vehicle_veto(
        paint, gray, thr["gray_p50"], diag, thr["gray_thr"], strong
    )
    print(f"vehicle veto: examined {v_exam} comps  dropped {v_drop}")
    print(f"vehicle veto thin: examined {v_thin_exam} comps  dropped {v_thin_drop}")
    print(f"carve-out recovery: {car_carved + shape_carved + v_carved} px")
    paint, t_drop, t_px, t_halo = precision_trim(paint, support)
    print(f"precision trim: dropped {t_drop} comps / {t_px} px (low-support), halo-trimmed {t_halo} px")
    pb = thr["pathB"]
    print(f"pathB: candB {pb['cand']} px  kept {pb['comps']} comps / {pb['px']} px  "
          f"{100.0 * pb['px'] / max(1, int((paint > 0).sum())):.1f}% of final paint")

    road_area = int((road > 0).sum())
    cover_img = 100.0 * int((paint > 0).sum()) / paint.size
    cover_road = 100.0 * int((paint > 0).sum()) / max(1, road_area)
    print(f"coverage: {cover_img:.4f}% image  {cover_road:.2f}% road")

    roads = cv2.imread(str(roads_path), cv2.IMREAD_COLOR)
    if roads is None:
        roads = img.copy()
    if roads.shape[:2] != img.shape[:2]:
        roads = cv2.resize(roads, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)

    dil = cv2.dilate(
        paint, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (odd(0.0015 * diag),) * 2)
    )
    no_paint, used = inpaint(roads, dil, args.inpaint)
    print(f"inpaint method: {used}")
    cv2.imwrite(str(outdir / f"{stem}_no_paint_pass1.png"), no_paint)

    min_area = max(4, int(2e-6 * diag * diag))
    max_passes = 3
    resid = np.zeros_like(paint)
    passes_used = 1
    for k in range(1, max_passes + 1):
        resid = redetect(no_paint, road, thr, thr["valid"])
        resid = drop_small(resid, min_area)
        gray_r = cv2.cvtColor(no_paint, cv2.COLOR_BGR2GRAY)
        resid, _ = drop_cars(resid, diag, gray_r, thr["gray_p50"], resid)
        resid, _ = shape_prior(resid, diag, gray_r, thr["gray_p50"], resid)
        r_px = int((resid > 0).sum())
        r_pct = 100.0 * r_px / max(1, road_area)
        print(f"residual pass{k}: {r_px} px  {r_pct:.4f}% road")
        if r_px == 0 or r_pct < 0.5 or k == max_passes:
            break
        res_dil = cv2.dilate(
            resid, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (odd(0.0015 * diag),) * 2)
        )
        no_paint, used_k = inpaint(no_paint, res_dil, args.inpaint)
        print(f"residual inpaint method pass{k + 1}: {used_k}")
        passes_used = k + 1
    print(f"passes used: {passes_used}")
    cv2.imwrite(str(outdir / f"{stem}_residualmask.png"), resid)

    cv2.imwrite(str(outdir / f"{stem}_paintmask.png"), paint)

    overlay = roads.copy()
    sel = paint > 0
    overlay[sel] = (0.6 * np.array(CYAN) + 0.4 * roads[sel].astype(np.float32)).astype(np.uint8)
    cv2.imwrite(str(outdir / f"{stem}_paint_overlay.png"), overlay)
    cv2.imwrite(str(outdir / f"{stem}_paint_only.png"), cv2.bitwise_and(roads, roads, mask=paint))
    cv2.imwrite(str(outdir / f"{stem}_no_paint.png"), no_paint)


if __name__ == "__main__":
    main()
