"""Cut the annotated scenes into 256x256 crop pairs (image, paint mask).

Run after you corrected the masks (see README.md):

    python build_dataset.py

The corrected human mask "<stem>_paintmask_corrected.png" wins when it exists.
Otherwise the auto paintmask is used and a warning is printed.
Result: dataset/train/{img,mask}/ and dataset/val/{img,mask}/.
"""

import random
import shutil
from pathlib import Path

import cv2

HERE = Path(__file__).resolve().parent
ANN_DIR = HERE / "annotations"
DATA_DIR = HERE / "dataset"

CROP = 256          # square crop size in pixels
STRIDE = 128        # step between crops (128 = 50% overlap)
MIN_ROAD_FRAC = 0.2  # skip crops that are mostly not road
VAL_FRAC = 0.15      # share of pairs moved to the validation split
SEED = 42            # so the split is the same on every run


def load_mask(folder, stem):
    """Corrected mask if the human made one, else the auto mask."""
    corrected = folder / (stem + "_paintmask_corrected.png")
    if corrected.exists():
        return cv2.imread(str(corrected), cv2.IMREAD_GRAYSCALE), "corrected"
    auto = folder / (stem + "_paintmask.png")
    return cv2.imread(str(auto), cv2.IMREAD_GRAYSCALE), "auto"


def main():
    img_dir = DATA_DIR / "train" / "img"
    mask_dir = DATA_DIR / "train" / "mask"
    img_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)

    pairs = []  # list of (img_path, mask_path) written under dataset/train

    for tag_dir in sorted(p for p in ANN_DIR.iterdir() if p.is_dir()):
        tag = tag_dir.name
        kept = 0
        for roads_path in sorted(tag_dir.glob("*_roads_only.png")):
            stem = roads_path.name[: -len("_roads_only.png")]
            roads = cv2.imread(str(roads_path))
            roadmask = cv2.imread(str(tag_dir / (stem + "_roadmask.png")),
                                  cv2.IMREAD_GRAYSCALE)
            paintmask, source = load_mask(tag_dir, stem)
            if roads is None or roadmask is None or paintmask is None:
                print("WARNING: missing files for", tag, stem)
                continue
            if source == "auto":
                print("WARNING: using uncorrected auto mask for", tag)

            height, width = roads.shape[:2]
            for row in range(0, height - CROP + 1, STRIDE):
                for col in range(0, width - CROP + 1, STRIDE):
                    sl = (slice(row, row + CROP), slice(col, col + CROP))
                    if (roadmask[sl] > 127).mean() < MIN_ROAD_FRAC:
                        continue

                    name = f"{tag}__r{row}c{col}.png"
                    cv2.imwrite(str(img_dir / name), roads[sl])
                    # Store the mask as clean 0/255 grayscale.
                    binary = (paintmask[sl] > 127).astype("uint8") * 255
                    cv2.imwrite(str(mask_dir / name), binary)
                    pairs.append(name)
                    kept += 1
        print(f"{tag}: {kept} crops")

    # Deterministic shuffle, then move the tail of the list to val.
    random.Random(SEED).shuffle(pairs)
    n_val = int(len(pairs) * VAL_FRAC)
    (DATA_DIR / "val" / "img").mkdir(parents=True, exist_ok=True)
    (DATA_DIR / "val" / "mask").mkdir(parents=True, exist_ok=True)
    for name in pairs[len(pairs) - n_val:]:
        for folder in ["img", "mask"]:
            shutil.move(str(DATA_DIR / "train" / folder / name),
                        str(DATA_DIR / "val" / folder / name))

    print(f"total pairs: {len(pairs)}  "
          f"train: {len(pairs) - n_val}  val: {n_val}")


if __name__ == "__main__":
    main()
