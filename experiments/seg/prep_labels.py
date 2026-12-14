"""Export one editable "paint" mask per scene into seg/annotations/<tag>/.

Run this once (from experiments/seg/):

    python prep_labels.py

For each scene it copies the freshest pipeline outputs (roads_only, paintmask,
roadmask) and writes an overlay PNG showing what the auto-detector painted.
You then fix the <stem>_paintmask.png by hand (see README.md).
"""

import shutil
from pathlib import Path

import cv2
import numpy as np

# Paths are all relative to this script so the kit works from anywhere.
HERE = Path(__file__).resolve().parent          # .../experiments/seg
REPO = HERE.parent.parent                       # repo root
PIPE_OUT = REPO / "experiments" / "out"         # where the pipeline writes results
ANN_DIR = HERE / "annotations"                  # where our labels are collected

# tag -> input scene image (paths relative to the repo root)
TAGS = {
    "junction": "examples/10_input_junction_zoom19.png",
    "boulevard": "examples/17_input_boulevard_zoom20.png",
    "scene3": "screenshot-2026-12-11_13-32-25-brave-origin.png",
    "scene4": "screenshot-2026-12-11_13-33-03-brave-origin.png",
    "scene5": "screenshot-2026-12-11_13-33-21-brave-origin.png",
}

# Freshest first: we take the first folder that contains <stem>_roads_only.png.
PIPELINE_DIRS = ["final24", "final23", "thr_p85"]


def find_source_dir(tag, stem):
    """Return the newest pipeline folder for this tag that has our files."""
    for name in PIPELINE_DIRS:
        candidate = PIPE_OUT / name / tag
        if (candidate / (stem + "_roads_only.png")).exists():
            return candidate
    return None


def main():
    for tag, rel_input in TAGS.items():
        stem = Path(rel_input).stem
        src = find_source_dir(tag, stem)
        if src is None:
            print("WARNING: no pipeline output found for", tag, "- skipping")
            continue

        out_dir = ANN_DIR / tag
        out_dir.mkdir(parents=True, exist_ok=True)

        # Copy the three images we care about, keeping their original names.
        for suffix in ["_roads_only.png", "_paintmask.png", "_roadmask.png"]:
            shutil.copyfile(src / (stem + suffix), out_dir / (stem + suffix))

        # Build a visual reference: road pixels with the paint mask tinted cyan.
        roads = cv2.imread(str(src / (stem + "_roads_only.png")))
        paintmask = cv2.imread(str(src / (stem + "_paintmask.png")),
                               cv2.IMREAD_GRAYSCALE)
        paint = paintmask > 127
        cyan = np.array([255, 255, 0], dtype=np.float32)  # BGR cyan
        blend = roads.astype(np.float32) * 0.4 + cyan * 0.6
        roads[paint] = blend[paint].astype(np.uint8)
        cv2.imwrite(str(out_dir / (stem + "_overlay.png")), roads)

        print(f"{tag}: copied from {src.relative_to(REPO)}")


if __name__ == "__main__":
    main()
