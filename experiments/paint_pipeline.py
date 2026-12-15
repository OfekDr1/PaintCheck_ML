"""Paint detection with the trained U-Net + LaMa inpainting.

Usage:
    python paint_pipeline.py <image> <outdir> [--model <path>]

Road mask from road_auto2.py -> U-Net paint prediction -> LaMa inpaint.
Writes _roadmask, _roads_only, _paintmask, _paint_overlay, _paint_only,
_no_paint into outdir.
"""
import argparse
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
ROAD_SCRIPT = SCRIPT_DIR / "road_auto2.py"
DEFAULT_MODEL = SCRIPT_DIR / "seg" / "runs" / "unet_best.pt"
CYAN = (255, 255, 0)
TILE = 256
STRIDE = 256
BATCH = 8
THRESHOLD = 0.5
IMG_MEAN = [0.485, 0.456, 0.406]
IMG_STD = [0.229, 0.224, 0.225]


def ensure_libs(subdir, module):
    """Try importing module; on failure add SCRIPT_DIR/subdir to sys.path."""
    try:
        __import__(module)
        return True
    except ImportError:
        pass
    lib_dir = SCRIPT_DIR / subdir
    if lib_dir.is_dir():
        sys.path.insert(0, str(lib_dir))
    try:
        __import__(module)
        return True
    except ImportError:
        return False


def pad_to_tile(img):
    """Reflect-pad bottom/right so tiling covers the image exactly."""
    h, w = img.shape[:2]
    pad_h = (-h) % TILE
    pad_w = (-w) % TILE
    padded = cv2.copyMakeBorder(img, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT)
    return padded, h, w


def predict_paint(roads, model_path):
    """Run the U-Net over 256x256 tiles and return a binary paint mask."""
    if not ensure_libs(Path("seg") / "smp_libs", "segmentation_models_pytorch"):
        sys.exit(
            f"segmentation_models_pytorch not found; add {SCRIPT_DIR / 'seg' / 'smp_libs'} "
            "to PYTHONPATH"
        )
    import segmentation_models_pytorch as smp
    import torch

    model = smp.Unet(encoder_name="resnet34", encoder_weights=None,
                     in_channels=3, classes=1)
    model.load_state_dict(torch.load(str(model_path), map_location="cpu"))
    model.eval()

    padded, height, width = pad_to_tile(roads)
    ph, pw = padded.shape[:2]
    tiles, positions = [], []
    for row in range(0, ph, STRIDE):
        for col in range(0, pw, STRIDE):
            tiles.append(padded[row:row + TILE, col:col + TILE])
            positions.append((row, col))

    probs = np.zeros((ph, pw), dtype=np.float32)
    with torch.no_grad():
        for start in range(0, len(tiles), BATCH):
            batch = np.stack(tiles[start:start + BATCH]).astype(np.float32) / 255.0
            batch = torch.from_numpy(batch[:, :, :, ::-1].copy()).permute(0, 3, 1, 2)
            for c in range(3):
                batch[:, c] = (batch[:, c] - IMG_MEAN[c]) / IMG_STD[c]
            out = torch.sigmoid(model(batch)).squeeze(1).numpy()
            for (row, col), tile_prob in zip(positions[start:start + BATCH], out):
                probs[row:row + TILE, col:col + TILE] = tile_prob

    probs = probs[:height, :width]
    return (probs > THRESHOLD).astype(np.uint8) * 255


def inpaint(roads, mask):
    """Inpaint with LaMa; fall back to TELEA r5 on failure."""
    h, w = roads.shape[:2]
    if ensure_libs("lama_libs", "simple_lama_inpainting"):
        try:
            from PIL import Image
            from simple_lama_inpainting import SimpleLama

            lama = SimpleLama()
            rgb = cv2.cvtColor(roads, cv2.COLOR_BGR2RGB)
            m = (mask > 0).astype(np.uint8) * 255
            out = np.array(lama(Image.fromarray(rgb), Image.fromarray(m)))[..., :3]
            if out.shape[:2] != (h, w):
                out = cv2.resize(out, (w, h), interpolation=cv2.INTER_LINEAR)
            return cv2.cvtColor(out, cv2.COLOR_RGB2BGR)
        except Exception as exc:  # noqa: BLE001
            print(f"[paint_pipeline] LaMa failed ({exc}); using TELEA r5")
    return cv2.inpaint(roads, mask, 5, cv2.INPAINT_TELEA)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("outdir")
    ap.add_argument("--model", default=str(DEFAULT_MODEL))
    args = ap.parse_args()

    img_path = Path(args.image)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    stem = img_path.stem

    subprocess.run(
        [sys.executable, str(ROAD_SCRIPT), str(img_path), str(outdir)], check=True
    )
    mask_path = outdir / f"{stem}_roadmask.png"
    roads_path = outdir / f"{stem}_roads_only.png"

    road = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    roads = cv2.imread(str(roads_path), cv2.IMREAD_COLOR)
    if road is None or roads is None:
        sys.exit("cannot read road mask or roads_only image")

    paint = predict_paint(roads, Path(args.model))
    cv2.imwrite(str(outdir / f"{stem}_paintmask.png"), paint)

    dil = cv2.dilate(
        paint, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    )
    no_paint = inpaint(roads, dil)
    cv2.imwrite(str(outdir / f"{stem}_no_paint.png"), no_paint)

    overlay = roads.copy()
    sel = paint > 0
    overlay[sel] = (
        0.6 * np.array(CYAN) + 0.4 * roads[sel].astype(np.float32)
    ).astype(np.uint8)
    cv2.imwrite(str(outdir / f"{stem}_paint_overlay.png"), overlay)
    cv2.imwrite(
        str(outdir / f"{stem}_paint_only.png"),
        cv2.bitwise_and(roads, roads, mask=paint),
    )

    paint_px = int((paint > 0).sum())
    road_px = max(1, int((road > 0).sum()))
    print(f"model: {args.model}")
    print(f"paint: {paint_px} px  {100.0 * paint_px / road_px:.2f}% of road")
    for name in ("roadmask", "roads_only", "paintmask", "paint_overlay",
                 "paint_only", "no_paint"):
        print(f"  {outdir / f'{stem}_{name}.png'}")


if __name__ == "__main__":
    main()
