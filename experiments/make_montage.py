"""Build a 2x2 evidence montage per tag.

Usage: python make_montage.py [RESULTS]

Reads the input crop from the repo examples (read-only) and the pipeline
outputs from <script>/out/<RESULTS>/<tag>/, arranges input / roads_only /
paint_overlay / no_paint in a 2x2 grid of (iw//2, ih//2) cells (aspect fit,
labelled), and writes <script>/out/evidence_<tag>.png.
"""
import sys
from pathlib import Path

import cv2
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
REPO = SCRIPT_DIR.parent
BASE = SCRIPT_DIR / "out"
RESULTS = sys.argv[1] if len(sys.argv) > 1 else "final11"
FINAL = BASE / RESULTS
EXAMPLES = REPO / "examples"
SUFFIXES = ["_roads_only.png", "_paint_overlay.png", "_no_paint.png"]
LABELS = ["input", "roads_only", "paint_overlay", "no_paint"]


def discover():
    """(tag, stem) for every <FINAL>/<tag>/*_roadmask.png."""
    if not FINAL.is_dir():
        raise SystemExit(f"MISSING results dir: {FINAL}")
    scenes = []
    for d in sorted(p for p in FINAL.iterdir() if p.is_dir()):
        for f in sorted(d.glob("*_roadmask.png")):
            scenes.append((d.name, f.name[: -len("_roadmask.png")]))
    if not scenes:
        raise SystemExit(f"no *_roadmask.png under {FINAL}")
    return scenes


def fit(img, cw, ch):
    ih, iw = img.shape[:2]
    s = min(cw / float(iw), ch / float(ih))
    return cv2.resize(img, (max(1, int(iw * s)), max(1, int(ih * s))),
                      interpolation=cv2.INTER_AREA)


def cell(img, cw, ch, label):
    out = np.zeros((ch, cw, 3), np.uint8)
    if img is not None:
        small = fit(img, cw, ch)
        y = (ch - small.shape[0]) // 2
        x = (cw - small.shape[1]) // 2
        out[y:y + small.shape[0], x:x + small.shape[1]] = small
    cv2.putText(out, label, (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2,
                cv2.LINE_AA)
    return out


def find(tag, suffix):
    hits = sorted((FINAL / tag).glob("*" + suffix))
    return cv2.imread(str(hits[0]), cv2.IMREAD_COLOR) if hits else None


def main():
    for tag, stem in discover():
        inp_path = EXAMPLES / f"{stem}.png"
        if not inp_path.exists():
            inp_path = REPO / f"{stem}.png"
        inp = cv2.imread(str(inp_path), cv2.IMREAD_COLOR)
        roads = find(tag, SUFFIXES[0])
        ref = roads if roads is not None else inp
        if ref is None:
            print(f"[montage] {tag}: no input found, skipping")
            continue
        ih, iw = ref.shape[:2]
        cw, ch = iw // 2, ih // 2
        imgs = [inp] + [find(tag, s) for s in SUFFIXES]
        cells = [cell(im, cw, ch, lab) for im, lab in zip(imgs, LABELS)]
        top = np.hstack([cells[0], cells[1]])
        bottom = np.hstack([cells[2], cells[3]])
        montage = np.vstack([top, bottom])
        out = BASE / f"evidence_{tag}.png"
        cv2.imwrite(str(out), montage)
        missing = [lab for im, lab in zip(imgs, LABELS) if im is None]
        print(f"{tag}: wrote {out} ({montage.shape[1]}x{montage.shape[0]})"
              + (f", missing: {missing}" if missing else ""))


if __name__ == "__main__":
    main()
