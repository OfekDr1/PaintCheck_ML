"""PaintCheck eval: permissive thin-component candidate set vs stored paint mask.

Repo is read-only; road masks untouched. Writes only under <script>/out/eval/.
"""
import sys
from pathlib import Path

import cv2
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
REPO = SCRIPT_DIR.parent
BASE = SCRIPT_DIR / "out"
OUT = BASE / "eval"
OUT.mkdir(parents=True, exist_ok=True)

RESULTS = sys.argv[1] if len(sys.argv) > 1 else "final6"


def discover():
    """(tag, stem) for every <RESULTS>/<tag>/*_roadmask.png."""
    root = BASE / RESULTS
    if not root.is_dir():
        raise SystemExit(f"MISSING results dir: {root}")
    scenes = []
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        for f in sorted(d.glob("*_roadmask.png")):
            scenes.append((d.name, f.name[: -len("_roadmask.png")]))
    if not scenes:
        raise SystemExit(f"no *_roadmask.png under {root}")
    return scenes


def load_mask(path, shape):
    m = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if m is None:
        raise SystemExit(f"MISSING: {path}")
    if m.shape != shape:
        m = cv2.resize(m, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
    return m > 127


def thin_components(cand, diag, gray, road_p50):
    n, lab, st, _ = cv2.connectedComponentsWithStats(cand.astype(np.uint8), connectivity=8)
    d = cv2.distanceTransform(cand.astype(np.uint8), cv2.DIST_L2, 5)
    keep = np.zeros(cand.shape, bool)
    dmax_abs, fill_abs = 0.008 * diag, 0.004 * diag
    ring_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    fat_comps = fat_px = shadow_comps = shadow_px = 0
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
        # vehicle-blob exclusion: queue-car highlights are small, compact, bright
        # blobs; stripes/dashes/arrows are elongated or larger.
        aspect = max(w, h) / float(max(1, min(w, h)))
        if area < 800 and aspect < 3.0 and fill > 0.55:
            continue
        # fat-body exclusion: merged queues/vans, not paint
        if fill > 0.40 and maxd > 0.003 * diag:
            fat_comps += 1
            fat_px += int(area)
            continue
        # shadow exclusion: vehicles cast a dark band beside the body; flat paint does not
        ring = (cv2.dilate(comp.astype(np.uint8), ring_k) > 0).astype(bool) & ~comp
        if ring.any() and np.percentile(gray[ring], 10) < road_p50 - 25:
            shadow_comps += 1
            shadow_px += int(area)
            continue
        keep |= comp
    return keep, n - 1, (fat_comps, fat_px, shadow_comps, shadow_px)


def run(tag, stem):
    img_path = REPO / "examples" / f"{stem}.png"
    if not img_path.exists():
        img_path = REPO / f"{stem}.png"
    img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
    if img is None:
        raise SystemExit(f"MISSING: {img_path}")
    h, w = img.shape[:2]
    diag = float(np.hypot(h, w))

    d6 = BASE / RESULTS / tag
    road = load_mask(d6 / f"{stem}_roadmask.png", (h, w))
    paint = load_mask(d6 / f"{stem}_paintmask.png", (h, w))

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    sat = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[:, :, 1]  # S (computed, unused by gates)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))
    tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, k)

    p85 = float(np.percentile(gray[road], 85))
    road_p50 = float(np.median(gray[road]))
    cand = (tophat > 6) & (gray > p85) & road
    C, ncomp, excl = thin_components(cand, diag, gray, road_p50)
    fat_c, fat_p, sh_c, sh_p = excl

    nC, nP = int(C.sum()), int(paint.sum())
    inter = int((paint & C).sum())
    recall = 100.0 * inter / nC if nC else 0.0
    prec_c = 100.0 * inter / nP if nP else 0.0
    paint_road = 100.0 * nP / int(road.sum()) if road.sum() else 0.0
    road_px = int(road.sum())
    red_px = nP - inter  # |paint & ~C|
    red_pct_road = 100.0 * red_px / road_px if road_px else 0.0

    roads_only_path = d6 / f"{stem}_roads_only.png"
    ro = cv2.imread(str(roads_only_path), cv2.IMREAD_COLOR)
    if ro is None:
        raise SystemExit(f"MISSING: {roads_only_path}")
    if ro.shape[:2] != (h, w):
        ro = cv2.resize(ro, (w, h), interpolation=cv2.INTER_NEAREST)

    ov = ro.copy()
    layers = [
        (paint & C, (0, 255, 0)),    # hit
        (C & ~paint, (0, 255, 255)), # missed
        (paint & ~C, (0, 0, 255)),   # suspect FP
    ]
    for m, col in layers:
        layer = np.zeros_like(ov)
        layer[m] = col
        ov = np.where(m[:, :, None], (0.4 * ov + 0.6 * layer).astype(np.uint8), ov)
    out_png = OUT / f"{tag}_eval.png"
    cv2.imwrite(str(out_png), ov)

    print(f"\n[{tag}] {stem}  img={w}x{h} diag={diag:.1f} p85={p85:.1f} candpx={int(cand.sum())} "
          f"rawcomps={ncomp} keptcomps={cv2.connectedComponents(C.astype(np.uint8))[0]-1}")
    print(f"  C px        = {nC}")
    print(f"  fat-body dropped = {fat_c} comps / {fat_p} px   "
          f"shadow dropped = {sh_c} comps / {sh_p} px  (road_p50={road_p50:.1f})")
    print(f"  paint px    = {nP}")
    print(f"  recall      = {recall:.1f}%  (|paint&C|/|C|)")
    print(f"  precision_c = {prec_c:.1f}%  (|paint&C|/|paint|)")
    print(f"  paint/road  = {paint_road:.2f}%")
    print(f"  red_px      = {red_px}  (|paint&~C|)")
    print(f"  red%road    = {red_pct_road:.2f}%  (|paint&~C|/|road|)")
    print(f"  overlay     = {out_png}")
    return dict(tag=tag, C=nC, paint=nP, recall=recall, prec=prec_c, pr=paint_road, png=out_png)


if __name__ == "__main__":
    rows = [run(t, s) for t, s in discover()]
    print("\n| scene | C px | paint px | recall% | precision_c% | paint/road% |")
    print("|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['tag']} | {r['C']} | {r['paint']} | {r['recall']:.1f} | {r['prec']:.1f} | {r['pr']:.2f} |")
