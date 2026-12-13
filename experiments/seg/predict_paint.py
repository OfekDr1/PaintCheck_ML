"""Run the trained U-Net on one annotated scene.

    python predict_paint.py <tag>

Writes runs/<tag>_pred_mask.png and runs/<tag>_pred_overlay.png, then prints
IoU/Dice against the corrected mask if there is one (otherwise against the
auto paintmask, which is not a human label).
"""

import sys
from pathlib import Path

import cv2
import numpy as np
import segmentation_models_pytorch as smp
import torch

from train_seg import IMG_MEAN, IMG_STD  # same normalisation the model saw

HERE = Path(__file__).resolve().parent
ANN_DIR = HERE / "annotations"
RUNS_DIR = HERE / "runs"

TILE = 256
STRIDE = 256
BATCH = 8
THRESHOLD = 0.5


def pad_to_multiple(img, step=TILE):
    """Pad (bottom/right, reflect) so tiling covers the image exactly.

    TILE is a multiple of 16, so the padded size is U-Net-safe too.
    """
    h, w = img.shape[:2]
    pad_h = (-h) % step
    pad_w = (-w) % step
    padded = cv2.copyMakeBorder(img, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT)
    return padded, h, w


@torch.no_grad()
def predict_tiles(model, roads_rgb):
    """Slide 256x256 tiles, batch them, return one probability map."""
    padded, height, width = pad_to_multiple(roads_rgb)
    ph, pw = padded.shape[:2]

    tiles, positions = [], []
    for row in range(0, ph, STRIDE):
        for col in range(0, pw, STRIDE):
            crop = padded[row:row + TILE, col:col + TILE]
            tiles.append(crop)
            positions.append((row, col))

    probs = np.zeros((ph, pw), dtype=np.float32)
    for start in range(0, len(tiles), BATCH):
        batch = np.stack(tiles[start:start + BATCH]).astype(np.float32) / 255.0
        # BGR -> RGB, then NCHW.
        batch = torch.from_numpy(batch[:, :, :, ::-1].copy()).permute(0, 3, 1, 2)
        for c in range(3):
            batch[:, c] = (batch[:, c] - IMG_MEAN[c]) / IMG_STD[c]
        out = torch.sigmoid(model(batch)).squeeze(1).numpy()
        for (row, col), tile_prob in zip(positions[start:start + BATCH], out):
            probs[row:row + TILE, col:col + TILE] = tile_prob

    return probs[:height, :width]


def main():
    if len(sys.argv) != 2:
        print("usage: python predict_paint.py <tag>")
        return
    tag = sys.argv[1]

    tag_dir = ANN_DIR / tag
    roads_files = sorted(tag_dir.glob("*_roads_only.png"))
    if not roads_files:
        print(f"no roads_only image in {tag_dir} - run prep_labels.py first")
        return
    roads_path = roads_files[0]
    stem = roads_path.name[: -len("_roads_only.png")]

    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    model = smp.Unet(encoder_name="resnet34", encoder_weights=None,
                     in_channels=3, classes=1)
    model.load_state_dict(torch.load(str(RUNS_DIR / "unet_best.pt"),
                                     map_location="cpu"))
    model.eval()

    roads = cv2.imread(str(roads_path))
    probs = predict_tiles(model, roads)
    pred = (probs > THRESHOLD).astype(np.uint8)

    cv2.imwrite(str(RUNS_DIR / f"{tag}_pred_mask.png"), pred * 255)

    # Same cyan tint trick as prep_labels.py, so overlays look alike.
    overlay = roads.copy()
    cyan = np.array([255, 255, 0], dtype=np.float32)
    blend = overlay.astype(np.float32) * 0.4 + cyan * 0.6
    sel = pred > 0
    overlay[sel] = blend[sel].astype(np.uint8)
    cv2.imwrite(str(RUNS_DIR / f"{tag}_pred_overlay.png"), overlay)

    # Score against human ground truth if it exists, else against the auto mask.
    corrected = tag_dir / (stem + "_paintmask_corrected.png")
    if corrected.exists():
        gt = cv2.imread(str(corrected), cv2.IMREAD_GRAYSCALE) > 127
        label = "vs CORRECTED mask"
    else:
        auto = cv2.imread(str(tag_dir / (stem + "_paintmask.png")),
                          cv2.IMREAD_GRAYSCALE)
        gt = auto > 127
        label = "vs AUTO mask (not human GT)"

    pred_b = pred > 0
    inter = np.logical_and(pred_b, gt).sum()
    union = np.logical_or(pred_b, gt).sum()
    iou = inter / union if union else 0.0
    dice = 2 * inter / (pred_b.sum() + gt.sum()) if gt.sum() + pred_b.sum() else 0.0
    print(f"{tag}: IoU {iou:.4f}  Dice {dice:.4f}  ({label})")


if __name__ == "__main__":
    main()
