# PaintCheck

Turns a satellite image into a roads-only image (everything that is not a road is blacked out) plus a matching binary road mask.

Road extraction model: [UAV4GEO GeoDeep "roads"](https://huggingface.co/datasets/UAV4GEO/GeoDeep-Models) - an ONNX semantic segmentation model trained on Google Earth satellite imagery.

## Run

    python road_geodeep.py <satellite_image> [output_dir]

Writes `<name>_roads_only.png` and `<name>_roadmask.png` to the output directory (default `output`).

See `examples/` for labeled example outputs.
