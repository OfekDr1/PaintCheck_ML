# PaintCheck

Turns a satellite image into a roads-only image (everything that is not a road is blacked out) plus a matching binary road mask.

Road extraction model: [UAV4GEO GeoDeep "roads"](https://huggingface.co/datasets/UAV4GEO/GeoDeep-Models) - an ONNX semantic segmentation model trained on Google Earth satellite imagery.

## Run

    python road_geodeep.py <satellite_image> [output_dir]

Writes `<name>_roads_only.png` and `<name>_roadmask.png` to the output directory (default `output`).

See `examples/` for labeled example outputs.

## Paint extraction (classical baseline)

Detects road paint (lane markings) by brightness/top-hat contrast within the road area and inpaints it away. Usage:

    python paint_remove.py <satellite_image>

This runs road extraction first, then writes six sibling files next to the input:

- `_roadmask.png` - binary road mask
- `_roads_only.png` - non-road pixels blacked out
- `_paintmask.png` - detected paint mask
- `_paint_overlay.png` - detected paint drawn over the input
- `_paint_only.png` - detected paint on black
- `_no_paint.png` - inpainted paint-free base image

This is a fixed-threshold baseline (see `examples/` files 10-23, where the same gates fail to transfer between scenes); it is meant to be replaced by a synthetic-trained model.
