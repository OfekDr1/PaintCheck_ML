# PaintCheck - pipeline step 1: roads-only extraction

Input: a satellite image. Output: the same image with everything that is
not road removed, plus the matching binary road mask - the training input
for the paint-condition model (step 2, to be trained).

## Run

    python road_geodeep.py <satellite_image> [output_dir]

Outputs (written to output_dir, default `output`):
- `<stem>_roads_only.png` - original pixels where road, black everywhere else
- `<stem>_roadmask.png`  - binary mask, white = road (pixel-aligned with the above)

## How it works

1. The UAV4GEO GeoDeep road segmenter (ONNX, trained on Google Earth
   satellite imagery) classifies overlapping 512x512 tiles; the image is
   upscaled 2x first to match the model's ~21 cm/px training resolution.
2. The raw mask goes through a cleanup chain: component shape filter ->
   vegetation/saturation color gate -> morphological open (edge teeth) ->
   close (pinholes) -> enclosed-hole fill -> small-fragment prune.

`examples/` holds a labeled gallery of outputs, intermediates, and parked
experiments - see `examples/README.md`. Everything removed during cleanup
is recoverable from git history (snapshot commit `35548b3`).
