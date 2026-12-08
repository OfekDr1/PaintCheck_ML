"""Debug helper: show where the YOLO road model sees roads.

Usage:
    python road_debug.py <satellite_image> [output_image] [conf]

Writes the image back with every detection drawn on it (road masks
highlighted, class + confidence labelled) and prints each detection's
class, probability and location. Use it to eyeball what the model
actually sees before chipping.
"""

import sys
from pathlib import Path

import cv2
from huggingface_hub import hf_hub_download
from ultralytics import YOLO

# Same YOLOv8-seg road model as road_chip.py.
MODEL_REPO = "pemix09/satellite-images-segmentation"
WEIGHTS_FILE = "runs/segment/train-road-car/weights/best.pt"
DEFAULT_CONF = 0.1


def main() -> None:
    if len(sys.argv) not in (2, 3, 4):
        sys.exit(f"usage: python {Path(sys.argv[0]).name} <satellite_image> [output_image] [conf]")

    image_path = Path(sys.argv[1])
    if not image_path.exists():
        sys.exit(f"error: no such image: {image_path}")
    out_path = Path(sys.argv[2]) if len(sys.argv) >= 3 else Path(image_path.stem + "_roads.jpg")
    conf = float(sys.argv[3]) if len(sys.argv) == 4 else DEFAULT_CONF

    img = cv2.imread(str(image_path))
    if img is None:
        sys.exit(f"error: could not read image (unsupported or corrupt): {image_path}")
    h, w = img.shape[:2]
    imgsz = min(4096, max(640, ((max(h, w) + 31) // 32) * 32))

    weights = hf_hub_download(MODEL_REPO, WEIGHTS_FILE)  # cached after first download
    model = YOLO(weights)
    result = model.predict(img, conf=conf, imgsz=imgsz, verbose=False)[0]

    annotated = result.plot()  # masks + boxes + "class conf" labels drawn on the image
    if not cv2.imwrite(str(out_path), annotated):
        sys.exit(f"error: could not write {out_path}")
    print(f"saved: {out_path}")

    for box in result.boxes:
        name = model.names[int(box.cls)]
        prob = float(box.conf)
        x1, y1, x2, y2 = (round(v) for v in box.xyxy[0].tolist())
        print(f"{name} p={prob:.2f} box=({x1},{y1})-({x2},{y2})")


if __name__ == "__main__":
    main()
