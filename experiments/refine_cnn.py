"""CNN refinement of a stored paint mask: reclassify thin "yellow" candidates.

Usage:
    python refine_cnn.py <image> <outdir>

Repo is read-only for road code / paint_final.py; this only reads final21
outputs and writes <outdir>/<stem>_refined_{paintmask,paint_overlay,paint_only,no_paint}.png.
Run with: PYTHONPATH=lama_libs .venv/bin/python refine_cnn.py ...
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

SCRIPT_DIR = Path(__file__).resolve().parent
FINAL21 = SCRIPT_DIR / "out" / "final21"
EXAMPLES = SCRIPT_DIR.parent / "examples"
CYAN = (255, 255, 0)
TAG = {
    "junction": "10_input_junction_zoom19",
    "boulevard": "17_input_boulevard_zoom20",
}
SEED = 0
PAD = 17

if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
from paint_final import inpaint  # noqa: E402  (LaMa with TELEA r5 fallback)

try:  # has_shadow lives in paint_final; reimplement only if unavailable
    from paint_final import has_shadow  # noqa: E402
except ImportError:  # pragma: no cover

    def has_shadow(comp_mask, gray, road_p50):
        comp = (comp_mask > 0).astype(np.uint8)
        ring = cv2.dilate(
            comp, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        ) - comp
        vals = gray[ring > 0]
        if not vals.size:
            return False
        return float(np.percentile(vals, 10)) < road_p50 - 25


def load_mask(path, shape):
    m = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if m is None:
        raise SystemExit(f"MISSING: {path}")
    if m.shape != shape:
        m = cv2.resize(m, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
    return m > 127


def thin_components(cand, diag, gray, road_p50):
    """Mirror of eval_paint.thin_components: thin filter + vehicle exclusions."""
    n, lab, st, _ = cv2.connectedComponentsWithStats(
        cand.astype(np.uint8), connectivity=8
    )
    d = cv2.distanceTransform(cand.astype(np.uint8), cv2.DIST_L2, 5)
    keep = np.zeros(cand.shape, bool)
    dmax_abs, fill_abs = 0.008 * diag, 0.004 * diag
    ring_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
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
        if fill > 0.40 and maxd > 0.003 * diag:  # fat-body exclusion
            continue
        ring = (cv2.dilate(comp.astype(np.uint8), ring_k) > 0).astype(bool) & ~comp
        if ring.any() and np.percentile(gray[ring], 10) < road_p50 - 25:
            continue
        keep |= comp
    return keep


def resolve_scene(stem):
    for scene, s in TAG.items():
        if s == stem:
            return scene, FINAL21 / scene
    for d in sorted(p for p in FINAL21.iterdir() if p.is_dir()):
        if (d / f"{stem}_roadmask.png").exists():
            return d.name, d
    raise SystemExit(f"no final21 dir for stem {stem!r} (looked in {FINAL21})")


def sample(idx, k, rng):
    idx = np.flatnonzero(idx)
    if idx.size == 0:
        return np.empty(0, np.int64)
    replace = idx.size < k
    return rng.choice(idx, size=k, replace=replace)


class PatchSet(Dataset):
    def __init__(self, padded, centers, labels):
        self.pad = padded  # (H+16, W+16, 3) float32 in [0,1]
        self.centers = centers
        self.labels = labels

    def __len__(self):
        return len(self.centers)

    def __getitem__(self, i):
        y, x = divmod(int(self.centers[i]), self.pad.shape[1])
        h = PAD // 2
        patch = self.pad[y - h:y + h + 1, x - h:x + h + 1]
        return torch.from_numpy(patch.transpose(2, 0, 1).copy()), int(self.labels[i])


class TinyCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(4),
            nn.Flatten(),
            nn.Linear(32 * 16, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(64, 2),
        )

    def forward(self, x):
        return self.net(x)


def main():
    if len(sys.argv) != 3:
        raise SystemExit("usage: python refine_cnn.py <image> <outdir>")
    img_path = Path(sys.argv[1]).resolve()
    outdir = Path(sys.argv[2])
    outdir.mkdir(parents=True, exist_ok=True)
    stem = img_path.stem

    img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
    if img is None:
        raise SystemExit(f"MISSING: {img_path}")
    h, w = img.shape[:2]
    diag = float(np.hypot(h, w))

    scene, d6 = resolve_scene(stem)
    road = load_mask(d6 / f"{stem}_roadmask.png", (h, w))
    paint = load_mask(d6 / f"{stem}_paintmask.png", (h, w))
    roads_only = cv2.imread(str(d6 / f"{stem}_roads_only.png"), cv2.IMREAD_COLOR)
    if roads_only is None:
        raise SystemExit(f"MISSING: {d6 / f'{stem}_roads_only.png'}")
    if roads_only.shape[:2] != (h, w):
        roads_only = cv2.resize(roads_only, (w, h), interpolation=cv2.INTER_NEAREST)
    no_paint_img = cv2.imread(str(d6 / f"{stem}_no_paint.png"), cv2.IMREAD_COLOR)
    if no_paint_img is None:
        raise SystemExit(f"MISSING: {d6 / f'{stem}_no_paint.png'}")
    if no_paint_img.shape[:2] != (h, w):
        no_paint_img = cv2.resize(
            no_paint_img, (w, h), interpolation=cv2.INTER_NEAREST
        )

    # --- recompute C exactly like eval_paint.py -------------------------------
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    k31 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))
    tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, k31)
    p85 = float(np.percentile(gray[road], 85))
    road_p50 = float(np.median(gray[road]))
    cand = (tophat > 6) & (gray > p85) & road
    C = thin_components(cand, diag, gray, road_p50)
    print(f"[{scene}] {stem} {w}x{h} diag={diag:.1f} p85={p85:.1f} "
          f"road_p50={road_p50:.1f} |C|={int(C.sum())} |paint|={int(paint.sum())}")

    # --- junk: LaMa-reconstruction detections that survive paint removal ------
    gray_np = cv2.cvtColor(no_paint_img, cv2.COLOR_BGR2GRAY)
    tophat_np = cv2.morphologyEx(gray_np, cv2.MORPH_TOPHAT, k31)
    p90_tophat = float(np.percentile(tophat[road], 90))
    s_orig = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[..., 1]
    s_np = cv2.cvtColor(no_paint_img, cv2.COLOR_BGR2HSV)[..., 1]
    p95_s = float(np.percentile(s_orig[road], 95))
    junk = (
        road
        & (tophat_np > max(7.0, 0.15 * p90_tophat))
        & (gray_np > p85)
        & (s_np < p95_s)
    )
    paint_dil = cv2.dilate(paint.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    junk &= ~paint_dil
    print(f"junk px available={int(junk.sum())}")

    # --- dataset: 17x17 RGB patches, reflect-padded borders ------------------
    rng = np.random.default_rng(SEED)
    pad8 = cv2.copyMakeBorder(
        img, PAD // 2, PAD // 2, PAD // 2, PAD // 2, cv2.BORDER_REFLECT_101
    )
    padded = (pad8.astype(np.float32) / 255.0)
    pw = w + 2 * (PAD // 2)

    pos_idx = np.flatnonzero((paint & C).ravel())
    junk_idx = np.flatnonzero(junk.ravel())
    easy_idx = np.flatnonzero((road & (tophat < 3)).ravel())
    pos = sample(pos_idx, 20000, rng)
    junkneg = sample(junk_idx, 15000, rng)
    easy = sample(easy_idx, 10000, rng)
    centers = np.concatenate([pos, junkneg, easy])
    labels = np.concatenate([
        np.ones(len(pos), np.int64),
        np.zeros(len(junkneg), np.int64),
        np.zeros(len(easy), np.int64),
    ])
    h8 = PAD // 2
    ys_c, xs_c = centers // w, centers % w
    ctr = (ys_c + h8) * pw + (xs_c + h8)  # original flat (y*w+x) -> padded flat ((y+8)*pw + (x+8))
    print(f"dataset: pos={len(pos)} junk={len(junkneg)} easy={len(easy)} "
          f"(avail pos={int(len(pos_idx))} junk={int(len(junk_idx))} "
          f"easy={int(len(easy_idx))}) -> {len(ctr)} patches")

    ds = PatchSet(padded, ctr, labels)
    dl = DataLoader(ds, batch_size=256, shuffle=True, num_workers=0)

    torch.manual_seed(SEED)
    model = TinyCNN()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    lossf = nn.CrossEntropyLoss()

    for epoch in range(1, 5):
        model.train()
        correct = total = 0
        running = 0.0
        for xb, yb in dl:
            n = xb.shape[0]
            yb = yb.long()
            opt.zero_grad()
            logits = model(xb)
            loss = lossf(logits, yb)
            loss.backward()
            opt.step()
            running += float(loss) * n
            correct += int((logits.argmax(1) == yb).sum())
            total += n
        print(f"epoch {epoch}: loss={running / max(1, total):.4f} "
              f"train_acc={100.0 * correct / max(1, total):.2f}%")

    # --- inference on YELLOW = C & ~paintmask --------------------------------
    model.eval()
    yellow = C & ~paint
    ys, xs = np.nonzero(yellow)
    print(f"yellow px={int(yellow.sum())}")
    accepted = np.zeros(yellow.shape, bool)
    if ys.size:
        padded_flat = padded.reshape(-1, 3)
        yf = (ys + h8) * pw + (xs + h8)
        offs = np.array(
            [((dy - h8) * pw + (dx - h8)) for dy in range(PAD) for dx in range(PAD)]
        )
        probs = np.empty(ys.size, np.float32)
        with torch.no_grad():
            for s in range(0, ys.size, 4096):
                idx = yf[s:s + 4096]
                gather = idx[:, None] + offs[None, :]
                patch = padded_flat[gather].reshape(idx.size, PAD, PAD, 3)
                t = torch.from_numpy(
                    patch.transpose(0, 3, 1, 2).astype(np.float32).copy()
                )
                probs[s:s + idx.size] = torch.softmax(model(t), 1)[:, 1].numpy()
        keep = probs > 0.60
        accepted[ys[keep], xs[keep]] = True

    n_acc_raw = int(accepted.sum())
    n, lab, st, _ = cv2.connectedComponentsWithStats(
        accepted.astype(np.uint8), connectivity=8
    )
    clean = np.zeros_like(accepted)
    comps = 0
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] < 3:
            continue
        comp = lab == i
        if has_shadow(comp, gray, road_p50):
            continue
        clean |= comp
        comps += 1
    accepted = clean

    refined = paint | accepted
    road_px = max(1, int(road.sum()))
    print(f"accepted px={n_acc_raw} -> cleaned={int(accepted.sum())} "
          f"comps={comps}")
    print(f"refined coverage={100.0 * int(refined.sum()) / road_px:.2f}% road "
          f"(paint was {100.0 * int(paint.sum()) / road_px:.2f}%)")

    # --- save outputs --------------------------------------------------------
    pm = (refined.astype(np.uint8) * 255)
    cv2.imwrite(str(outdir / f"{stem}_refined_paintmask.png"), pm)

    overlay = roads_only.copy()
    sel = refined
    overlay[sel] = (
        0.6 * np.array(CYAN) + 0.4 * roads_only[sel].astype(np.float32)
    ).astype(np.uint8)
    cv2.imwrite(str(outdir / f"{stem}_refined_paint_overlay.png"), overlay)
    cv2.imwrite(
        str(outdir / f"{stem}_refined_paint_only.png"),
        cv2.bitwise_and(roads_only, roads_only, mask=pm),
    )

    dil = cv2.dilate(pm, np.ones((3, 3), np.uint8), iterations=1)
    no_paint, used = inpaint(roads_only, dil, "lama")
    cv2.imwrite(str(outdir / f"{stem}_refined_no_paint.png"), no_paint)
    print(f"inpaint method: {used}")
    print(f"done -> {outdir}")


if __name__ == "__main__":
    main()
