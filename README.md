# PaintCheck

PaintCheck turns a satellite image into a roads-only image, detects the road paint (lane markings), and produces a paint-free inpainted base.

The pipeline has two stages:

1. **Road extraction** - [UAV4GEO GeoDeep "roads"](https://huggingface.co/datasets/UAV4GEO/GeoDeep-Models) ONNX semantic segmentation with auto-scale selection (geo-referenced scale chosen per image) and resolution-proportional cleanup. Implemented in `experiments/road_auto2.py`; the single-scale helper lives in `road_geodeep.py`.
2. **Paint extraction and inpainting** - adaptive, per-image paint gates (brightness tophat, saturation, edge bands, vehicle/shadow veto, component carve-out and precision trim) followed by LaMa (or TELEA) inpainting. Implemented in `experiments/paint_final.py`.

## Run

Install dependencies:

    pip install -r requirements.txt

Run the full two-stage pipeline on a satellite image:

    python experiments/paint_final.py <satellite_image> <outdir>

This runs road extraction first and writes to `<outdir>`:

- `<name>_roadmask.png` - binary road mask
- `<name>_roads_only.png` - non-road pixels blacked out
- `<name>_paintmask.png` - detected paint mask
- `<name>_paint_overlay.png` - detected paint drawn over the input
- `<name>_paint_only.png` - detected paint on black
- `<name>_no_paint.png` - inpainted paint-free base image

Road extraction alone:

    python experiments/road_auto2.py <satellite_image> <outdir>

## Segmentation training kit

`experiments/seg/` contains a small PyTorch U-Net kit that learns the paint mask from `roads_only` images, from label export and manual correction through dataset building, training and prediction. See `experiments/seg/README.md` for the workflow.

## Evaluation

`experiments/eval_paint.py` scores stored paint masks against the vehicle-free candidate set. Experimental notes and the classical ablation history are in `experiments/REPORT.md`.

## Examples

Labeled pipeline outputs (road, paint, inpainting, evidence montages, evaluation audits), threshold comparisons, and segmentation test-set tables are in `examples/` with descriptions in `examples/README.md`. The project deck is in `Presentation/`.
