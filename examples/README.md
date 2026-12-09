# PaintCheck pipeline - examples

| File | What it is |
|---|---|
| 01_final_roads_only_geodeep.png | FINAL OUTPUT - roads-only image: GeoDeep road segmenter at 2x scale + cleanup chain (shape filter, color gate, open/close, hole fill, prune). Produced by road_geodeep.py. |
| 02_final_roadmask_geodeep.png | FINAL OUTPUT - matching binary road mask (white = road), same run. |
| 09_geodeep_raw_before_cleanup.png | INTERMEDIATE - GeoDeep 2x output before the cleanup chain: edge "teeth", junction holes, park speckle. Shows what the cleanup fixes. |
| 03_yolo_roads_only_comparison.png | COMPARISON - previous YOLO-based roads-only image: same road network but with the park blob and pale forecourt junk YOLO could not drop. Superseded by 01. |
| 04_paint_overlay_experiment.jpg | EXPERIMENT (parked) - light-based paint detector: roads red, detected road paint cyan. No training involved. |
| 05_paint_scoremap_experiment.jpg | EXPERIMENT (parked) - per-tile paint-remaining scores on road-dense tiles (green>=70, orange>=30, magenta<30). |
| 06_training_kernel_demo.jpg | TRAINING ILLUSTRATION - random 256x256 training window anchored on a road pixel (left, green box) and the exact crop the model receives (right). |
| 07_yolo_chips_sample.jpg | PIPELINE v1 - sample 256x256 road chip from road_chip.py (the legacy chips pipeline is preserved in git history). |
| 08_yolo_chips_overlay.jpg | PIPELINE v1 - chip selection map: green boxes = tiles kept as chips. |

Regenerate the final output: python road_geodeep.py <satellite_image> [output_dir]
