"""Judge every component of an auto paint mask for one scene.

Run from experiments/seg/:

    python label_assist.py [tag]

`tag` picks the stem and the annotations/<tag> folder from TAGS (default
boulevard). Writes runs/<tag>_suspicion.png (all components tinted by suspicion
plus their id) and runs/<tag>_contact.png (2x-zoom crops of the 40 largest
components), then prints the stats table. Read-only: nothing is fixed here.
"""

import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent      # .../experiments/seg
RUNS = HERE / "runs"

TAGS = {
    "junction": "10_input_junction_zoom19",
    "boulevard": "17_input_boulevard_zoom20",
    "scene3": "screenshot-2026-12-11_13-32-25-brave-origin",
    "scene4": "screenshot-2026-12-11_13-33-03-brave-origin",
    "scene5": "screenshot-2026-12-11_13-33-21-brave-origin",
    "scene6": "screenshot-2026-12-13_15-29-12-brave-origin",
    "scene7": "screenshot-2026-12-13_15-29-22-brave-origin",
    "scene8": "screenshot-2026-12-13_15-29-50-brave-origin",
    "scene9": "screenshot-2026-12-13_15-30-03-brave-origin",
    "scene10": "screenshot-2026-12-13_15-30-27-brave-origin",
    "scene11": "screenshot-2026-12-13_15-30-39-brave-origin",
    "scene12": "screenshot-2026-12-13_18-08-42-brave-origin",
    "scene13": "screenshot-2026-12-13_18-08-57-brave-origin",
    "scene14": "screenshot-2026-12-13_18-09-50-brave-origin",
    "scene15": "screenshot-2026-12-13_18-11-13-brave-origin",
    "scene16": "screenshot-2026-12-13_18-11-30-brave-origin",
    "scene17": "screenshot-2026-12-13_18-12-09-brave-origin",
    "scene18": "screenshot-2026-12-13_18-12-49-brave-origin",
    "scene19": "screenshot-2026-12-13_18-14-44-brave-origin",
    "scene20": "screenshot-2026-12-13_18-15-09-brave-origin",
    "scene21": "screenshot-2026-12-13_18-16-00-brave-origin",
    "scene22": "screenshot-2026-12-13_18-16-32-brave-origin",
    "scene23": "screenshot-2026-12-13_18-16-53-brave-origin",
    "scene24": "screenshot-2026-12-13_18-17-08-brave-origin",
    "scene25": "screenshot-2026-12-13_18-18-16-brave-origin",
    "scene26": "screenshot-2026-12-13_18-18-53-brave-origin",
    "scene27": "screenshot-2026-12-13_18-19-04-brave-origin",
    "scene28": "screenshot-2026-12-13_18-19-25-brave-origin",
    "scene29": "screenshot-2026-12-13_18-20-25-brave-origin",
    "scene30": "screenshot-2026-12-13_18-21-57-brave-origin",
    "scene31": "screenshot-2026-12-13_18-22-08-brave-origin",
    "scene32": "screenshot-2026-12-13_18-22-24-brave-origin",
    "scene33": "screenshot-2026-12-13_21-15-08-brave-origin",
    "scene34": "screenshot-2026-12-13_21-15-21-brave-origin",
    "scene35": "screenshot-2026-12-13_21-15-42-brave-origin",
    "scene36": "screenshot-2026-12-13_21-15-50-brave-origin",
    "scene37": "screenshot-2026-12-13_21-16-02-brave-origin",
    "scene38": "screenshot-2026-12-13_21-16-21-brave-origin",
    "scene39": "screenshot-2026-12-13_22-15-31-brave-origin",
    "scene40": "screenshot-2026-12-13_22-17-40-brave-origin",
    "scene41": "screenshot-2026-12-13_22-17-52-brave-origin",
    "scene42": "screenshot-2026-12-13_22-41-12-brave-origin",
    "scene43": "screenshot-2026-12-13_22-41-24-brave-origin",
    "scene44": "screenshot-2026-12-13_22-42-29-brave-origin",
    "scene45": "screenshot-2026-12-13_22-43-13-brave-origin",
    "scene46": "screenshot-2026-12-13_22-43-21-brave-origin",
    "scene47": "screenshot-2026-12-13_22-43-34-brave-origin",
    "scene48": "screenshot-2026-12-14_19-40-56-brave-origin",
    "scene49": "screenshot-2026-12-14_19-41-30-brave-origin",
    "scene50": "screenshot-2026-12-14_19-41-48-brave-origin",
    "scene51": "screenshot-2026-12-14_19-42-20-brave-origin",
    "scene52": "screenshot-2026-12-14_19-43-53-brave-origin",
    "scene53": "screenshot-2026-12-14_19-44-00-brave-origin",
    "scene54": "screenshot-2026-12-14_19-44-06-brave-origin",
    "scene55": "screenshot-2026-12-14_19-45-02-brave-origin",
    "scene56": "screenshot-2026-12-14_19-45-18-brave-origin",
    "scene57": "screenshot-2026-12-14_19-45-28-brave-origin",
    "scene58": "screenshot-2026-12-14_19-45-33-brave-origin",
    "scene59": "screenshot-2026-12-14_19-45-39-brave-origin",
    "scene60": "screenshot-2026-12-14_19-45-48-brave-origin",
    "scene61": "screenshot-2026-12-14_19-45-55-brave-origin",
    "scene62": "screenshot-2026-12-14_19-46-01-brave-origin",
    "scene63": "screenshot-2026-12-14_19-46-21-brave-origin",
}
DEFAULT_TAG = "boulevard"

N_CONTACT = 40
CELL_W, CELL_H = 240, 180                    # crop size inside a contact cell
HEADER = 20                                  # pixels above each crop for the label
COLS = 8
ID_MIN_AREA = 200                            # only label components this big
DILATE_K = 5                                 # ring kernel for the contrast probe

JUNK = (0, 0, 255)      # BGR red
CHECK = (0, 255, 255)   # BGR yellow
PAINT = (0, 255, 0)     # BGR green


def load(ann, stem, name, flags=cv2.IMREAD_GRAYSCALE):
    img = cv2.imread(str(ann / f"{stem}_{name}.png"), flags)
    if img is None:
        raise SystemExit(f"missing input: {stem}_{name}.png")
    return img


def tint(base, mask, color, alpha):
    """Blend `color` into `base` wherever mask is true."""
    sel = mask.astype(bool)
    if not sel.any():
        return base
    out = base.copy()
    patch = out[sel].astype(np.float32)
    patch = patch * (1.0 - alpha) + np.array(color, np.float32) * alpha
    out[sel] = patch.astype(np.uint8)
    return out


def main():
    tag = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_TAG
    if tag not in TAGS:
        raise SystemExit(f"unknown tag {tag!r}; pick one of {', '.join(TAGS)}")
    stem = TAGS[tag]
    ann = HERE / "annotations" / tag

    paint = load(ann, stem, "paintmask")
    roads = cv2.imread(str(ann / f"{stem}_roads_only.png"), cv2.IMREAD_COLOR)
    roadmask = load(ann, stem, "roadmask")
    gray = cv2.cvtColor(roads, cv2.COLOR_BGR2GRAY)

    n, labels, stats, cents = cv2.connectedComponentsWithStats(
        (paint > 0).astype(np.uint8), connectivity=8)
    diag = float(np.hypot(*gray.shape))
    maxd_limit = 0.0025 * diag
    road_p50 = float(np.median(gray[roadmask > 0])) if (roadmask > 0).any() else 0.0
    kernel = np.ones((DILATE_K, DILATE_K), np.uint8)

    # Relabel so id 1..N follows area-desc order (skipping the background 0).
    order = sorted(range(1, n), key=lambda i: -int(stats[i, cv2.CC_STAT_AREA]))
    remap = np.zeros(n, np.int32)
    for new_id, old_id in enumerate(order, start=1):
        remap[old_id] = new_id
    ids = remap[labels]

    comps = []
    for old in order:
        area = int(stats[old, cv2.CC_STAT_AREA])
        x, y = int(stats[old, cv2.CC_STAT_LEFT]), int(stats[old, cv2.CC_STAT_TOP])
        w, h = int(stats[old, cv2.CC_STAT_WIDTH]), int(stats[old, cv2.CC_STAT_HEIGHT])
        cx, cy = float(cents[old][0]), float(cents[old][1])

        mask = (labels == old).astype(np.uint8)
        maxd = float(cv2.distanceTransform(mask, cv2.DIST_L2, 5).max())

        ring = cv2.dilate(mask, kernel) - mask
        ring_p10 = float(np.percentile(gray[ring > 0], 10)) if (ring > 0).any() else 0.0

        aspect = max(w, h) / max(1.0, min(w, h))
        fill = area / float(w * h)

        if ((fill > 0.6 and maxd > maxd_limit)
                or (aspect < 2.5 and area > 150 and fill > 0.5)
                or (ring_p10 < road_p50 - 25)):
            suspect = "junk"
        elif aspect > 4 or maxd <= 2:
            suspect = "paint"
        else:
            suspect = "check"

        comps.append(dict(id=remap[old], area=area, bbox=(x, y, w, h),
                          center=(cx, cy), aspect=aspect, fill=fill, maxd=maxd,
                          ring_p10=ring_p10, suspect=suspect))

    comps.sort(key=lambda c: c["id"])

    # --- suspicion overview -------------------------------------------------
    vis = roads.copy()
    for name, color, alpha in (("junk", JUNK, 0.6), ("check", CHECK, 0.6),
                               ("paint", PAINT, 0.4)):
        want = [c["id"] for c in comps if c["suspect"] == name]
        if want:
            vis = tint(vis, np.isin(ids, want), color, alpha)

    for c in comps:
        if c["area"] < ID_MIN_AREA:
            continue
        x, y, w, h = c["bbox"]
        tx = int(np.clip(x + w + 2, 0, vis.shape[1] - 14))
        ty = int(np.clip(y + max(9, h // 2), 9, vis.shape[0] - 3))
        cv2.putText(vis, str(c["id"]), (tx, ty), cv2.FONT_HERSHEY_SIMPLEX,
                    0.35, (255, 255, 255), 1, cv2.LINE_AA)

    RUNS.mkdir(parents=True, exist_ok=True)
    out_susp = RUNS / f"{tag}_suspicion.png"
    cv2.imwrite(str(out_susp), vis)

    # --- contact sheet of the largest components ----------------------------
    top = comps[:N_CONTACT]
    rows = (len(top) + COLS - 1) // COLS
    sheet = np.full((rows * (CELL_H + HEADER), COLS * CELL_W, 3), 30, np.uint8)

    for k, c in enumerate(top):
        r, col = divmod(k, COLS)
        cx, cy = c["center"]
        x0 = int(np.clip(round(cx) - CELL_W // 2, 0, roads.shape[1] - CELL_W))
        y0 = int(np.clip(round(cy) - CELL_H // 2, 0, roads.shape[0] - CELL_H))
        crop = roads[y0:y0 + CELL_H, x0:x0 + CELL_W].copy()
        sub = (ids[y0:y0 + CELL_H, x0:x0 + CELL_W] == c["id"])
        crop = tint(crop, sub, JUNK, 0.6)
        cy_top = r * (CELL_H + HEADER)
        sheet[cy_top + HEADER:cy_top + HEADER + CELL_H, col * CELL_W:(col + 1) * CELL_W] = crop
        label = f"id={c['id']:02d} a={c['area']} s={c['suspect']}"
        cv2.putText(sheet, label, (col * CELL_W + 4, cy_top + 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.rectangle(sheet, (col * CELL_W, cy_top + HEADER),
                      (col * CELL_W + CELL_W - 1, cy_top + HEADER + CELL_H - 1),
                      (80, 80, 80), 1)

    out_sheet = RUNS / f"{tag}_contact.png"
    cv2.imwrite(str(out_sheet), sheet)

    # --- report -------------------------------------------------------------
    counts = {}
    for name in ("junk", "check", "paint"):
        hit = [c for c in comps if c["suspect"] == name]
        counts[name] = (len(hit), sum(c["area"] for c in hit))
    print(f"components={len(comps)} {gray.shape[1]}x{gray.shape[0]} "
          f"paint_px={int((paint > 0).sum())} road_p50={road_p50:.1f} "
          f"maxd_limit={maxd_limit:.2f}")
    print("counts: " + "  ".join(f"{k}={v[0]}comps/{v[1]}px"
                                 for k, v in counts.items()))
    print(f"{'id':>3} {'area':>7} {'center':>15} {'aspec':>6} {'fill':>5} "
          f"{'maxd':>5} {'ring10':>6}  suspicion")
    for c in top:
        cx, cy = c["center"]
        ring = "-" if c["ring_p10"] == 0 else f"{c['ring_p10']:6.1f}"
        print(f"{c['id']:>3} {c['area']:>7} {cx:7.1f},{cy:7.1f} "
              f"{c['aspect']:>6.2f} {c['fill']:>5.2f} {c['maxd']:>5.2f} "
              f"{ring:>6}  {c['suspect']}")
    print(f"wrote {out_susp}")
    print(f"wrote {out_sheet}")


if __name__ == "__main__":
    main()
