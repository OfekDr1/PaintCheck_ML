"""Attribute C-missed pixels to the first blocking stage of paint_final.

Masks are read from <script>/out/<RESULTS> (RESULTS argv[1], default 'final15');
writes only under <script>/out/attrib/.
Constants/conditions are copied inline from paint_final.py (gates, filters) and
eval_paint.py (C, thin filter) so the numbers match those scripts exactly.
"""
import sys

import numpy as np
import cv2
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
REPO = SCRIPT_DIR.parent
RESULTS = sys.argv[1] if len(sys.argv) > 1 else "final15"
MASKS = SCRIPT_DIR / "out" / RESULTS
OUT = SCRIPT_DIR / "out" / "attrib"
OUT.mkdir(parents=True, exist_ok=True)
SCENES = [("junction", "10_input_junction_zoom19"),
          ("boulevard", "17_input_boulevard_zoom20")]
NMAX = 3000
RNG = np.random.default_rng(0)


def odd(v, lo=3):
    v = int(round(v))
    v = max(v, lo)
    return v if v % 2 else v + 1


def pct(arr, p):
    return float(np.percentile(arr, p)) if arr.size else 0.0


def cstats(mask):
    return cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8), connectivity=8)


# ---- copied verbatim from paint_final.py --------------------------------
def drop_small(mask, min_area):
    n, labels, stats, _ = cstats(mask)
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


def drop_cars(mask, diag, gray, road_p50):
    n, labels, stats, _ = cstats(mask)
    out = np.zeros_like(mask)
    amin = max(300.0, (0.012 * diag) ** 2)
    CAR_MIN = 150
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        aspect = max(w, h) / max(1, min(w, h))
        fill = area / float(w * h)
        if (CAR_MIN <= area < amin and aspect < 2.2 and fill > 0.5
                and has_shadow(labels == i, gray, road_p50)):
            continue
        out[labels == i] = 255
    return out


def hysteresis(strong, weak, diag):
    seed = strong > 0
    union = cv2.bitwise_or(strong, weak)
    n, labels, stats, _ = cstats(union)
    dist = cv2.distanceTransform((union > 0).astype(np.uint8), cv2.DIST_L2, 5)
    keep = np.zeros_like(strong)
    if n <= 1:
        return keep
    keep_ids = set(np.unique(labels[seed]).tolist())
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
    return keep


def edge_filter(mask, band, diag):
    n, labels, stats, _ = cstats(mask)
    out = np.zeros_like(mask)
    for i in range(1, n):
        area = stats[i, cv2.CC_STAT_AREA]
        sel = labels == i
        band_mean = float(band[sel].mean()) if band[sel].size else 0.0
        if area < 0.001 * diag * diag and band_mean > 0.85:
            continue
        out[sel] = 255
    return out


def shape_prior(mask, diag, gray, road_p50):
    m = (mask > 0).astype(np.uint8)
    dist = cv2.distanceTransform(m, cv2.DIST_L2, 5)
    n, labels, stats, _ = cstats(mask)
    out = np.zeros_like(mask)
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        sel = labels == i
        aspect = max(w, h) / max(1, min(w, h))
        fill = area / float(w * h)
        maxd = float(dist[sel].max())
        if (aspect < 2.5 and fill > 0.40 and 150 < area < 600
                and has_shadow(sel, gray, road_p50)):
            continue
        if maxd > 0.008 * diag:
            continue
        if fill > 0.70 and maxd > 0.0025 * diag and aspect < 4.0:
            continue
        out[sel] = 255
    return out


def curb_band_filter(mask, band, diag):
    n, labels, stats, _ = cstats(mask)
    dist = cv2.distanceTransform((mask > 0).astype(np.uint8), cv2.DIST_L2, 5)
    out = np.zeros_like(mask)
    for i in range(1, n):
        area = stats[i, cv2.CC_STAT_AREA]
        sel = labels == i
        band_mean = float(band[sel].mean()) if band[sel].size else 0.0
        maxd = float(dist[sel].max()) if area else 0.0
        if band_mean > 0.5 and maxd > 0.0022 * diag:
            continue
        out[sel] = 255
    return out


def vehicle_veto(mask, gray, road_p50, diag, gray_p85):
    n, labels, stats, _ = cstats(mask)
    dist = cv2.distanceTransform((mask > 0).astype(np.uint8), cv2.DIST_L2, 5)
    out = mask.copy()
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        sel = labels == i
        fill = area / float(max(1, w * h))
        maxd = float(dist[sel].max()) if area else 0.0
        if fill > 0.45 and maxd > 0.0025 * diag and has_shadow(sel, gray, road_p50):
            out[sel] = 0
            continue
        if area < 800:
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
    return out


# ---- C exactly as eval_paint.py ----------------------------------------
def thin_components(cand, diag):
    n, lab, st, _ = cv2.connectedComponentsWithStats(cand.astype(np.uint8), connectivity=8)
    d = cv2.distanceTransform(cand.astype(np.uint8), cv2.DIST_L2, 5)
    keep = np.zeros(cand.shape, bool)
    dmax_abs, fill_abs = 0.008 * diag, 0.004 * diag
    for i in range(1, n):
        area = st[i, cv2.CC_STAT_AREA]
        w, h = st[i, cv2.CC_STAT_WIDTH], st[i, cv2.CC_STAT_HEIGHT]
        comp = lab == i
        maxd = float(d[comp].max()) if area else 0.0
        fill = area / float(max(1, w * h))
        if maxd > dmax_abs:
            continue
        if fill > 0.7 and maxd > fill_abs:
            continue
        aspect = max(w, h) / float(max(1, min(w, h)))
        if area < 800 and aspect < 3.0 and fill > 0.55:
            continue
        keep |= comp
    return keep


def load_mask(path, shape):
    m = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if m is None:
        raise SystemExit(f"MISSING: {path}")
    if m.shape != shape:
        m = cv2.resize(m, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
    return m > 127


STAGES = ["A1 gray_thr", "A2 tophat_thr", "A3 sat_thr",
          "A4 ratio 1.10bg (non-bright)", "B1 candB gates", "B2 thin/shape guards",
          "F1 min-area (strong comp)", "F2 car filter", "F3 edge band",
          "F3b curb band", "F4 shape clauses", "F5 vehicle veto",
          "NA survived"]
IDX = {s: i for i, s in enumerate(STAGES)}


def run(tag, stem):
    img_path = REPO / "examples" / f"{stem}.png"
    img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
    h, w = img.shape[:2]
    diag = float(np.hypot(h, w))
    road = load_mask(MASKS / tag / f"{stem}_roadmask.png", (h, w))
    paint = load_mask(MASKS / tag / f"{stem}_paintmask.png", (h, w))

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    sat = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[:, :, 1]
    tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT,
                              cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31)))
    on = road > 0
    g, t, s = gray[on], tophat[on], sat[on]
    gray_p50, gray_p90, gray_p99 = pct(g, 50), pct(g, 90), pct(g, 99)
    top_p90 = pct(t, 90)
    sat_p90, sat_p95 = pct(s, 90), pct(s, 95)
    sat_p97 = pct(s, 97)
    road_p50 = gray_p50
    gray_thr = float(np.percentile(gray[road > 0], 85))
    tophat_thr = max(7.0, 0.15 * top_p90)
    sat_thr = sat_p95

    strong_raw = (tophat > tophat_thr) & (gray > gray_thr) & (sat < sat_thr) & on
    valid = (strong_raw == 0).astype(np.float32)
    num = cv2.GaussianBlur(gray.astype(np.float32) * valid, (31, 31), 0)
    den = cv2.GaussianBlur(valid, (31, 31), 0)
    bg = num / np.maximum(den, 1e-3)
    bg[den < 0.05] = gray_p50
    a_pass = strong_raw & (gray > 1.10 * bg)

    p75_gray = float(np.percentile(gray[on], 75))
    bright_zone = bg > p75_gray
    candB = ((tophat > max(10.0, 0.4 * tophat_thr)) & (gray > p75_gray)
             & (sat < sat_thr) & on & bright_zone & (gray > 1.005 * bg))

    nB, lblB, stB, _ = cstats(candB)
    keepB = np.zeros(nB, bool)
    for i in range(1, nB):
        bw, bh = stB[i, cv2.CC_STAT_WIDTH], stB[i, cv2.CC_STAT_HEIGHT]
        area = stB[i, cv2.CC_STAT_AREA]
        aspect = max(bw, bh) / max(1, min(bw, bh))
        fill = area / float(max(1, bw * bh))
        if (aspect > 3.0 or area > 0.0004 * diag * diag) and fill < 0.85:
            keepB[i] = True
    keptB = keepB[lblB]
    keptB[lblB == 0] = False

    band = on & ~cv2.erode(
        road.astype(np.uint8),
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (odd(0.004 * diag),) * 2)).astype(bool)
    weak_raw = ((tophat > max(6.0, 0.45 * tophat_thr))
                & (gray > gray_p50 + 0.10 * (gray_p99 - gray_p50))
                & (sat < sat_p97) & on & ~band)
    weak = weak_raw & (gray > 1.05 * bg)

    min_area = max(8, int(2e-6 * diag * diag))
    strong0 = (a_pass | keptB).astype(np.uint8)
    n1, lab1, st1, _ = cstats(strong0)
    keep1 = np.zeros(n1, bool)
    keep1[0] = True
    for i in range(1, n1):
        keep1[i] = st1[i, cv2.CC_STAT_AREA] >= min_area

    strong1 = drop_small(strong0 * 255, min_area)
    n2, lab2, st2, _ = cstats(strong1)
    keep2 = np.zeros(n2, bool)
    keep2[0] = True
    amin = max(300.0, (0.012 * diag) ** 2)
    for i in range(1, n2):
        x, y, bw, bh, area = st2[i]
        aspect = max(bw, bh) / max(1, min(bw, bh))
        fill = area / float(bw * bh)
        keep2[i] = not (150 <= area < amin and aspect < 2.2 and fill > 0.5
                        and has_shadow(lab2 == i, gray, road_p50))

    paint_h = hysteresis(strong1, weak * 255, diag)
    nE, labE, stE, _ = cstats(paint_h)
    keepE = np.zeros(nE, bool)
    keepE[0] = True
    for i in range(1, nE):
        area = stE[i, cv2.CC_STAT_AREA]
        sel = labE == i
        bm = float(band[sel].mean()) if band[sel].size else 0.0
        keepE[i] = not (area < 0.001 * diag * diag and bm > 0.85)

    paint_e = edge_filter(paint_h, band, diag)
    paint_c = curb_band_filter(paint_e, band, diag)
    nCb, labCb, stCb, _ = cstats(paint_c)
    distCb = cv2.distanceTransform((paint_c > 0).astype(np.uint8), cv2.DIST_L2, 5)
    keepC = np.zeros(nCb, bool)
    keepC[0] = True
    for i in range(1, nCb):
        area = stCb[i, cv2.CC_STAT_AREA]
        sel = labCb == i
        bm = float(band[sel].mean()) if band[sel].size else 0.0
        maxd = float(distCb[sel].max()) if area else 0.0
        keepC[i] = not (bm > 0.5 and maxd > 0.0022 * diag)

    paint_s = shape_prior(paint_c, diag, gray, road_p50)
    nS, labS, stS, _ = cstats(paint_s)
    distS = cv2.distanceTransform((paint_s > 0).astype(np.uint8), cv2.DIST_L2, 5)
    keepS = np.zeros(nS, bool)
    keepS[0] = True
    for i in range(1, nS):
        x, y, bw, bh, area = stS[i]
        sel = labS == i
        aspect = max(bw, bh) / max(1, min(bw, bh))
        fill = area / float(bw * bh)
        maxd = float(distS[sel].max())
        # shape_prior keeps only comps that fail BOTH drop clauses (continue = drop)
        drop = ((aspect < 2.5 and fill > 0.40 and 150 < area < 600
                 and has_shadow(sel, gray, road_p50))
                or maxd > 0.008 * diag)
        drop = drop or (fill > 0.70 and maxd > 0.0025 * diag and aspect < 4.0)
        keepS[i] = not drop

    paint_v = vehicle_veto(paint_s, gray, road_p50, diag, gray_thr)
    nV, labV, stV, _ = cstats(paint_v)
    distV = cv2.distanceTransform((paint_v > 0).astype(np.uint8), cv2.DIST_L2, 5)
    keepV = np.zeros(nV, bool)
    keepV[0] = True
    for i in range(1, nV):
        x, y, bw, bh, area = stV[i]
        sel = labV == i
        fill = area / float(max(1, bw * bh))
        maxd = float(distV[sel].max()) if area else 0.0
        drop = fill > 0.45 and maxd > 0.0025 * diag and has_shadow(
            sel, gray, road_p50)
        if not drop and area < 800:
            comp = (sel > 0).astype(np.uint8)
            ring = cv2.dilate(
                comp, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            ) - comp
            vals = gray[ring > 0]
            if vals.size:
                r10 = float(np.percentile(vals, 10))
                r90 = float(np.percentile(vals, 90))
                drop = r10 < road_p50 - 25 and r90 > gray_thr
        keepV[i] = not drop

    # ---- C (eval_paint.py recipe) --------------------------------------
    p85 = float(np.percentile(gray[road], 85))
    cand = (tophat > 6) & (gray > p85) & road
    C = thin_components(cand, diag)
    missed = C & ~paint
    midx = np.flatnonzero(missed.ravel())
    n_pick = min(NMAX, midx.size)
    fi = RNG.choice(midx, size=n_pick, replace=False) if n_pick else np.zeros(0, np.int64)

    fl = lambda a: a.ravel()[fi]
    gv, tv, sv, bv = fl(gray), fl(tophat), fl(sat), fl(bg)
    a1 = gv > gray_thr
    a2 = tv > tophat_thr
    a3 = sv < sat_thr
    a4 = gv > 1.10 * bv
    in_candB = fl(candB)
    in_keptB = fl(keptB)
    bright = fl(bright_zone)

    stage = np.full(fi.size, -1, np.int32)
    rem = ~in_keptB
    m = rem & ~a1;                  stage[m] = IDX["A1 gray_thr"];   rem &= a1
    m = rem & ~a2;                  stage[m] = IDX["A2 tophat_thr"]; rem &= a2
    m = rem & ~a3;                  stage[m] = IDX["A3 sat_thr"];    rem &= a3
    ratio_fail = rem & ~a4
    m = ratio_fail & ~bright;       stage[m] = IDX["A4 ratio 1.10bg (non-bright)"]
    m = ratio_fail & bright & ~in_candB;  stage[m] = IDX["B1 candB gates"]
    m = ratio_fail & bright & in_candB;   stage[m] = IDX["B2 thin/shape guards"]

    surv = stage < 0
    l1, l2, le, lc = fl(lab1), fl(lab2), fl(labE), fl(labCb)
    ls, lv = fl(labS), fl(labV)
    f = surv & ~keep1[l1];                       stage[f] = IDX["F1 min-area (strong comp)"]
    f = surv & keep1[l1] & ~keep2[l2];           stage[f] = IDX["F2 car filter"]
    f = surv & keep1[l1] & keep2[l2] & ~keepE[le]; stage[f] = IDX["F3 edge band"]
    f = (surv & keep1[l1] & keep2[l2] & keepE[le] & ~keepC[lc])
    stage[f] = IDX["F3b curb band"]
    f = (surv & keep1[l1] & keep2[l2] & keepE[le] & keepC[lc] & ~keepS[ls])
    stage[f] = IDX["F4 shape clauses"]
    f = (surv & keep1[l1] & keep2[l2] & keepE[le] & keepC[lc] & keepS[ls]
         & ~keepV[lv])
    stage[f] = IDX["F5 vehicle veto"]
    stage[stage < 0] = IDX["NA survived"]

    share = np.zeros(len(STAGES))
    for i in range(len(STAGES)):
        share[i] = 100.0 * float((stage == i).sum()) / max(1, stage.size)

    # ---- C component detection stats -----------------------------------
    nC, labC, stC, _ = cstats(C)
    zero_n = zero_px = part_n = part_px = full_n = full_px = 0
    miss_zero = miss_part = 0
    for i in range(1, nC):
        sel = labC == i
        area = int(sel.sum())
        hit = int((paint & sel).sum())
        if hit == 0:
            zero_n += 1; zero_px += area; miss_zero += area
        elif hit >= area:
            full_n += 1; full_px += area
        else:
            part_n += 1; part_px += area; miss_part += area - hit
    return dict(tag=tag, stem=stem, w=w, h=h, diag=diag, gray_thr=gray_thr,
                tophat_thr=tophat_thr, sat_thr=sat_thr, C=int(C.sum()),
                missed=int(missed.sum()), n=int(n_pick), share=share,
                recall=100.0 * float((paint & C).sum()) / max(1, int(C.sum())),
                zero_n=zero_n, zero_px=zero_px, part_n=part_n, part_px=part_px,
                full_n=full_n, full_px=full_px, miss_zero=miss_zero, miss_part=miss_part)


rows = [run(t, s) for t, s in SCENES]
print(f"attrib: masks={MASKS}  seed=0  sample<= {NMAX} missed px of C")
for r in rows:
    print(f"[{r['tag']}] {r['w']}x{r['h']} diag={r['diag']:.1f} gray_thr={r['gray_thr']:.1f} "
          f"tophat_thr={r['tophat_thr']:.1f} sat_thr={r['sat_thr']:.0f} Cpx={r['C']} "
          f"missed={r['missed']} recall={r['recall']:.1f}% n={r['n']}")
print(f"{'first blocking stage':32s}" + "".join(f"{r['tag']:>10s}" for r in rows))
for i, s in enumerate(STAGES):
    print(f"{s:32s}" + "".join(f"{r['share'][i]:9.1f}%" for r in rows))
for r in rows:
    print(f"[{r['tag']}] C comps={r['zero_n'] + r['part_n'] + r['full_n']} "
          f"0%det={r['zero_n']} ({r['zero_px']}px) partial={r['part_n']} ({r['part_px']}px, "
          f"missed {r['miss_part']}px) 100%det={r['full_n']} ({r['full_px']}px)")
