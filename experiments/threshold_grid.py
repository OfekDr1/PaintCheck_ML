"""Assemble the threshold-sweep paint overlays into one 5x3 comparison grid."""

import os

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_ROOT = os.path.join(HERE, "out")
OUT_PATH = os.path.join(OUT_ROOT, "threshold_grid.png")

CROP_W, CROP_H, SEARCH_STEP = 600, 400, 50
CELL_H, TOP_BAND, LEFT_BAND, SEP, GRAY = CROP_H, 28, 90, 4, 128
ROW_TAG = "thr_{:s}"

ROWS = [("p70", "top 30% (p70)"), ("p75", "top 25% (p75)"),
        ("p80", "top 20% (p80)"), ("p85", "top 15% (p85)"),
        ("p90", "top 10% (p90)")]
COLS = [("scene3", "scene3 highway", "screenshot-2026-12-11_13-32-25-brave-origin"),
        ("scene4", "scene4 overpass", "screenshot-2026-12-11_13-33-03-brave-origin"),
        ("scene5", "scene5 urban", "screenshot-2026-12-11_13-33-21-brave-origin")]


def find_focus_window(scene, stem):
    path = os.path.join(OUT_ROOT, ROW_TAG.format("p85"), scene,
                        stem + "_paintmask.png")
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    h, w = img.shape[:2]
    cw, ch = min(CROP_W, w), min(CROP_H, h)
    mask = (img > 127).astype(np.uint8)
    integ = cv2.integral(mask)
    xs = sorted(set(list(range(0, w - cw + 1, SEARCH_STEP)) + [w - cw]))
    ys = sorted(set(list(range(0, h - ch + 1, SEARCH_STEP)) + [h - ch]))
    best, bx, by = -1, 0, 0
    for y in ys:
        for x in xs:
            white = int(integ[y + ch, x + cw] - integ[y, x + cw]
                        - integ[y + ch, x] + integ[y, x])
            if white > best:
                best, bx, by = white, x, y
    return (bx, by, cw, ch)


def load_cell(tag, scene, stem, win):
    path = os.path.join(OUT_ROOT, ROW_TAG.format(tag), scene,
                        stem + "_paint_overlay.png")
    img = cv2.imread(path) if os.path.isfile(path) else None
    if img is None or win is None:
        return None
    x, y, w, h = win
    h, w = min(h, img.shape[0] - y), min(w, img.shape[1] - x)
    return img[y:y + h, x:x + w]


def make_grid():
    windows = [find_focus_window(scene, stem) for scene, _, stem in COLS]
    for (scene, _, _), win in zip(COLS, windows):
        print(scene, "focus window:", win)
    cells = [[load_cell(tag, scene, stem, win)
              for (scene, _, stem), win in zip(COLS, windows)]
             for tag, _ in ROWS]
    col_w = [max([c.shape[1] for c in row if c is not None] or [CELL_H])
             for row in cells]
    for row in cells:
        for i, c in enumerate(row):
            if c is not None:
                col_w[i] = max(col_w[i], c.shape[1])
    cell_h = TOP_BAND + CELL_H
    total_w = LEFT_BAND + sum(col_w) + SEP * (len(COLS) - 1)
    total_h = len(ROWS) * cell_h + SEP * (len(ROWS) - 1)
    canvas = np.full((total_h, total_w, 3), 255, np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX

    y = 0
    for r, (_, row_label) in enumerate(ROWS):
        x = LEFT_BAND
        for c, (_, col_label, _) in enumerate(COLS):
            if r == 0:
                (tw, th), _ = cv2.getTextSize(col_label, font, 0.8, 2)
                cv2.putText(canvas, col_label,
                            (x + (col_w[c] - tw) // 2, (TOP_BAND + th) // 2),
                            font, 0.8, (0, 0, 0), 2, cv2.LINE_AA)
            cell = cells[r][c]
            if cell is None:
                cx, cy = x + col_w[c] // 2, y + TOP_BAND + CELL_H // 2
                cv2.putText(canvas, "MISSING", (cx - 55, cy - 8), font, 0.6,
                            (0, 0, 255), 2, cv2.LINE_AA)
                cv2.line(canvas, (cx - 40, cy - 40), (cx + 40, cy + 40),
                         (0, 0, 255), 3)
                cv2.line(canvas, (cx + 40, cy - 40), (cx - 40, cy + 40),
                         (0, 0, 255), 3)
            else:
                h, w = cell.shape[:2]
                canvas[y + TOP_BAND:y + TOP_BAND + h, x:x + w] = cell
            x += col_w[c] + SEP
        cv2.putText(canvas, row_label, (6, y + TOP_BAND + CELL_H // 2),
                    font, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
        y += cell_h + SEP

    for i in range(len(ROWS) - 1):
        yy = (i + 1) * cell_h + i * SEP
        canvas[yy:yy + SEP, :] = GRAY
    x = LEFT_BAND
    for c in range(len(COLS) - 1):
        x += col_w[c]
        canvas[:, x:x + SEP] = GRAY
        x += SEP
    return canvas


def main():
    os.makedirs(OUT_ROOT, exist_ok=True)
    grid = make_grid()
    cv2.imwrite(OUT_PATH, grid)
    print("wrote", OUT_PATH, grid.shape)


if __name__ == "__main__":
    main()
