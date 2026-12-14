"""Cut the annotated scenes into 256x256 crop pairs (image, paint mask).

Run after you corrected the masks (see README.md):

    python build_dataset.py

Every annotation subfolder that holds a corrected human mask
"<stem>_paintmask_corrected.png" is one scene. Scenes are split by IMAGE, not by
crop: the first few shuffled tags go to validation, the rest to training. So a
train crop and a val crop never come from the same photo.
Result: dataset/train/{img,mask}/ and dataset/val/{img,mask}/.
"""

import shutil
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ANN_DIR = HERE / "annotations"
DATA_DIR = HERE / "dataset"

CROP = 256               # square crop size in pixels
TRAIN_PER_IMG = 40       # crops cut from each training image
VAL_PER_IMG = 16         # crops cut from each validation image
PAINT_CENTER_FRAC = 0.5  # share of crops centred on a painted pixel
N_VAL_IMAGES = 12         # whole images (not crops) held out for validation
SEED = 42                # so the split and the crops are the same every run
CORRECTED_SUFFIX = "_paintmask_corrected.png"


def find_scenes():
    """All (tag, stem, folder) that have a corrected mask, sorted by tag."""
    scenes = []
    for tag_dir in sorted(p for p in ANN_DIR.iterdir() if p.is_dir()):
        for mask_path in sorted(tag_dir.glob("*" + CORRECTED_SUFFIX)):
            stem = mask_path.name[: -len(CORRECTED_SUFFIX)]
            scenes.append((tag_dir.name, stem, tag_dir))
    return scenes


def load_scene(tag_dir, stem):
    """roads-only colour image, road mask and corrected paint mask."""
    roads = cv2.imread(str(tag_dir / (stem + "_roads_only.png")))
    roadmask = cv2.imread(str(tag_dir / (stem + "_roadmask.png")),
                          cv2.IMREAD_GRAYSCALE)
    paint = cv2.imread(str(tag_dir / (stem + CORRECTED_SUFFIX)),
                       cv2.IMREAD_GRAYSCALE)
    return roads, roadmask, paint


def cut_crops(tag, stem, tag_dir, split, n, rng):
    """Write n random 256x256 crops of one image; return how many were written."""
    roads, roadmask, paint = load_scene(tag_dir, stem)
    if roads is None or roadmask is None or paint is None:
        print("WARNING: missing files for", tag, stem)
        return 0

    img_dir = DATA_DIR / split / "img"
    mask_dir = DATA_DIR / split / "mask"
    height, width = roads.shape[:2]
    half = CROP // 2
    paint_ys, paint_xs = np.nonzero(paint > 127)
    road_ys, road_xs = np.nonzero(roadmask > 127)

    for idx in range(n):
        # Half the crops are pulled towards paint so paint is not rare.
        if rng.random() < PAINT_CENTER_FRAC and len(paint_ys) > 0:
            pick = rng.integers(len(paint_ys))
            cy, cx = paint_ys[pick], paint_xs[pick]
        elif len(road_ys) > 0:
            pick = rng.integers(len(road_ys))
            cy, cx = road_ys[pick], road_xs[pick]
        else:
            cy, cx = rng.integers(height), rng.integers(width)

        # Keep the whole window inside the image.
        row = min(max(int(cy) - half, 0), height - CROP)
        col = min(max(int(cx) - half, 0), width - CROP)
        sl = (slice(row, row + CROP), slice(col, col + CROP))

        name = f"{tag}__{idx:02d}.png"
        cv2.imwrite(str(img_dir / name), roads[sl])
        # Store the mask as clean 0/255 grayscale.
        cv2.imwrite(str(mask_dir / name), (paint[sl] > 127).astype("uint8") * 255)
    return n


def main():
    scenes = find_scenes()
    if not scenes:
        print(f"no *{CORRECTED_SUFFIX} found under {ANN_DIR}")
        return

    # Image-level split: shuffle the sorted tags, first N_VAL_IMAGES -> val.
    tags = sorted({tag for tag, _, _ in scenes})
    rng = np.random.default_rng(SEED)
    shuffled = list(tags)
    rng.shuffle(shuffled)
    val_tags = set(shuffled[:N_VAL_IMAGES])
    train_tags = [t for t in tags if t not in val_tags]
    print(f"val images: {', '.join(t for t in tags if t in val_tags)} | "
          f"train images: {', '.join(train_tags)}")

    # Fresh output folders (these are generated files, not source).
    for split in ["train", "val"]:
        if (DATA_DIR / split).exists():
            shutil.rmtree(DATA_DIR / split)
        (DATA_DIR / split / "img").mkdir(parents=True)
        (DATA_DIR / split / "mask").mkdir(parents=True)

    totals = {"train": 0, "val": 0}
    for tag, stem, tag_dir in scenes:
        split = "val" if tag in val_tags else "train"
        n = VAL_PER_IMG if split == "val" else TRAIN_PER_IMG
        kept = cut_crops(tag, stem, tag_dir, split, n, rng)
        totals[split] += kept
        print(f"{tag} ({split}): {kept} crops")

    print(f"total crops: {totals['train'] + totals['val']}  "
          f"train: {totals['train']}  val: {totals['val']}")


if __name__ == "__main__":
    main()
