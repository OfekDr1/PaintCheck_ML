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

## Paint stage examples (10-23)

Two scenes, each through the full road + paint stage. **junction** = zoom-19 hazy scene where the classical gates work (paint coverage 9.6%). **boulevard** = zoom-20 sunlit scene where the same fixed gates FAIL to transfer (paint coverage 25.3%) — kept as evidence that per-image classical calibration does not generalize and a trained model is needed.

| File | What it is |
|---|---|
| 10_input_junction_zoom19.png | INPUT (junction) - zoom-19 hazy satellite scene. |
| 11_roadmask_geodeep_junction.png | ROAD MASK (junction) - binary road mask from GeoDeep + cleanup. |
| 12_roads_only_geodeep_junction.png | ROADS-ONLY (junction) - non-road pixels blacked out. |
| 13_paintmask_classical_junction.png | PAINT MASK (junction) - classical detector at fixed gates; 9.6% paint coverage. |
| 14_paint_overlay_classical_junction.png | CYAN OVERLAY (junction) - detected paint drawn over the input. |
| 15_paint_only_classical_junction.png | PAINT-ONLY (junction) - detected paint pixels on black. |
| 16_no_paint_inpainted_junction.png | INPAINTED PAINT-FREE BASE (junction) - paint removed via inpainting. |
| 17_input_boulevard_zoom20.png | INPUT (boulevard) - zoom-20 sunlit satellite scene. |
| 18_roadmask_geodeep_boulevard.png | ROAD MASK (boulevard) - binary road mask from GeoDeep + cleanup. |
| 19_roads_only_geodeep_boulevard.png | ROADS-ONLY (boulevard) - non-road pixels blacked out. |
| 20_paintmask_classical_boulevard_transfer_fail.png | PAINT MASK (boulevard) - same fixed gates TRANSFER FAIL; 25.3% paint coverage (over-detection in sunlight). |
| 21_paint_overlay_classical_boulevard_transfer_fail.png | CYAN OVERLAY (boulevard) - detected paint drawn over the input; shows the transfer failure. |
| 22_paint_only_classical_boulevard_transfer_fail.png | PAINT-ONLY (boulevard) - detected paint pixels on black; shows the transfer failure. |
| 23_no_paint_inpainted_boulevard_transfer_fail.png | INPAINTED PAINT-FREE BASE (boulevard) - paint removed via inpainting; shows the transfer failure. |

These were generated with:

    .venv/bin/python road_geodeep.py <image> <outdir>
    .venv/bin/python paint_remove.py <image>    # runs road extraction first

The paint gates are constants at the top of `paint_remove.py`: `TP_DELTA 22`, `GRAY_MIN 125`, `S_MAX 52`, `MIN_PAINT_AREA 20`, weak `14/115/65` (`WEAK_TP`/`WEAK_GRAY`/`WEAK_S`), with the road scale default of `1.25`.

## v21 pipeline results (24-35)

v21 replaces the per-image classical calibration above with a learned + adaptive stack: **auto-scale road extraction** (tile-level scale search picks the road scale per image instead of a hard-coded 1.25) + **adaptive paint gates** (TP/gray/saturation gates fit per scene rather than fixed constants) + **LaMa inpainting** for the paint-free base + **precision trim** (final precision pass that drops low-confidence residual paint). Evaluated against the vehicle-free candidate set: **junction recall 88.5% / precision_c 58.1%**, **boulevard recall 91.5% / precision_c 51.4%**. These results **supersede the classical results in 13-23**, which are kept only as evidence of the transfer failure. CNN refinement retired — final classical pipeline; numbers below are the final configuration.

| File | What it is |
|---|---|
| 24_paintmask_v21_junction.png | PAINT MASK (junction) - v21 adaptive gates + precision trim (no CNN). |
| 25_paint_overlay_v21_junction.png | CYAN OVERLAY (junction) - v21 paint drawn over the input. |
| 26_paint_only_v21_junction.png | PAINT-ONLY (junction) - v21 paint pixels on black. |
| 27_no_paint_lama_v21_junction.png | INPAINTED PAINT-FREE BASE (junction) - LaMa removal of the v21 mask. |
| 28_paintmask_v21_boulevard.png | PAINT MASK (boulevard) - v21 adaptive gates + precision trim (no CNN). |
| 29_paint_overlay_v21_boulevard.png | CYAN OVERLAY (boulevard) - v21 paint drawn over the input. |
| 30_paint_only_v21_boulevard.png | PAINT-ONLY (boulevard) - v21 paint pixels on black. |
| 31_no_paint_lama_v21_boulevard.png | INPAINTED PAINT-FREE BASE (boulevard) - LaMa removal of the v21 mask. |
| 32_evidence_montage_v21_junction.png | EVIDENCE MONTAGE (junction) - 2x2 panel: input / roads / paint overlay / no-paint. |
| 33_evidence_montage_v21_boulevard.png | EVIDENCE MONTAGE (boulevard) - 2x2 panel: input / roads / paint overlay / no-paint. |
| 34_eval_audit_v21_junction.png | EVAL AUDIT (junction) - green = detected, yellow = missed, red = suspect FP. |
| 35_eval_audit_v21_boulevard.png | EVAL AUDIT (boulevard) - green = detected, yellow = missed, red = suspect FP. |

## v21 on three new scenes (36-62)

Same pipeline version as 24-35 (**auto-scale road extraction** + **adaptive paint gates** + **LaMa inpainting** + **precision trim**, CNN refinement retired), run unchanged on three new screenshots. Each scene's block is `input, roadmask, roads_only, paintmask, paint_overlay, paint_only, no_paint, evidence, eval audit`.

- **scene3** (`screenshot-2026-12-11_13-32-25`, files **36-44**, scale 1.0, paint/road 21.40%): recall **93.0%**, precision_c **50.0%**, red **40,905 px = 10.71% road**.
- **scene4** (`screenshot-2026-12-11_13-33-03`, files **45-53**, scale 1.0, paint/road 8.69%): recall **74.8%**, precision_c **74.2%**, red **6,669 px = 2.24% road**.
- **scene5** (`screenshot-2026-12-11_13-33-21`, files **54-62**, scale 0.5, paint/road 12.25%): recall **75.0%**, precision_c **66.3%**, red **10,021 px = 4.12% road**.

## Simple brightness-only experiment (63-66)

Ablation demo, **not** the pipeline. `experiments/paint_simple.py` flags a road pixel iff it is simply **brighter than that image's asphalt median** (grayscale, `margin=0`) — no width/saturation/TP gates, no CNN, no trimming, no inpainting. Road mask and `roads_only` base are reused from the v21 `final21` outputs so only the paint decision changes.

| File | What it is |
|---|---|
| 63_simple_brightness_overlay_junction.png | CYAN OVERLAY (junction) - every road pixel brighter than the asphalt median. |
| 64_simple_brightness_overlay_boulevard.png | CYAN OVERLAY (boulevard) - same rule. |
| 65_simple_brightness_mask_junction.png | PAINT MASK (junction) - white = flagged. |
| 66_simple_brightness_mask_boulevard.png | PAINT MASK (boulevard) - white = flagged. |

- **junction**: asphalt median gray **98.0**, flagged **201,631 px = 47.75% of road** (12.99% of image).
- **boulevard**: asphalt median gray **118.0**, flagged **179,676 px = 47.18% of road** (11.89% of image).

For context v21 reports paint/road of **15.4% / 16.3%** on these two scenes, so brightness alone over-flags roughly **3x** — it cannot separate pale asphalt, lane markings and sun glint from real paint. Kept as the baseline the v21 stack is measured against.

## Brightness-bar ablation p90/p80 (67-68)

`paint_final.py --gray-pct` makes the brightness gate tunable (default 85 = top 15% brightest road pixels). Two settings run against the unchanged **p85** eval yardstick `C` (`eval_paint.py final22_p90 / final22_p80`), no CNN, LaMa requested but unavailable in this env so inpainting fell back to TELEA r5 (inpaint does not affect these numbers — painted px are measured pre-inpaint).

| File | What it is |
|---|---|
| 67_p90_top10pct_overlay_junction.png | CYAN OVERLAY (junction) - `--gray-pct 90`, top 10% brightness bar. |
| 68_p90_top10pct_overlay_boulevard.png | CYAN OVERLAY (boulevard) - `--gray-pct 90`, top 10% brightness bar. |

| scene | pct | gray_thr | paint/road% | recall% | precision_c% | red px |
|---|---|---|---|---|---|---|
| junction | 90 | 138.0 | 13.24 | 83.7 | 62.0 | 21,254 |
| junction | 85 (final21) | 130.0 | 15.4 | **93.6** | - | **26,406** |
| junction | 80 | 122.0 | 15.93 | 87.8 | 54.0 | 30,912 |
| boulevard | 90 | 146.0 | 12.54 | 73.4 | 52.4 | 22,746 |
| boulevard | 85 (final21) | 136.0 | 16.3 | **96.2** | - | **29,459** |
| boulevard | 80 | 132.0 | 17.45 | 91.3 | 46.8 | 35,348 |

Reading: raising the bar to p90 does cut red (junction -19.5%, boulevard -22.8%) but at a heavy recall cost (-9.9pt / -22.8pt) — it buys precision by dropping real paint. Lowering to p80 is strictly worse on both scenes: red rises past final21 while recall still falls short of it. p85 stays the operating point.

## Threshold comparison grid (69)

5x3 (top 30% to top 10%) sweep of the brightness-bar cut, one cell per combination: rows = top 30% / 25% / 20% / 15% / 10% of the brightness bar, columns = scene3 / scene4 / scene5, cyan = pixels classified as paint (`69_threshold_comparison_grid.png`). Top 15% is the selected setting — it keeps scene3 recall at 93.0% versus 70.9% (top 20%) and 88.2% (top 10%) while still trimming false positives.

## Segmentation model test-set photo table

`seg_pred_table.html` puts the three held-out scenes (boulevard, scene5, scene6) side by side as input / corrected ground-truth overlay / model prediction overlay, plus a second table of native-resolution 600x400 crops of the busiest paint window; cell images live in `examples/seg_pred_cells/`. Held-out scores: boulevard IoU 0.293 / Dice 0.453, scene5 IoU 0.255 / Dice 0.406, scene6 IoU 0.491 / Dice 0.659 — the model finds the big bright blobs but misses thin, low-contrast markings (worst on scene5).

## Segmentation model test-set photo table (32-scene training)

`seg_test32_table.html` puts all 6 held-out scenes (scene4, scene5, scene9, scene15, scene26, scene27) side by side as input / corrected ground-truth overlay / model prediction overlay, plus a second table of native-resolution 600x400 crops of the busiest corrected-paint window; cell images live in `examples/seg_test32_cells/`.
Table file: `examples/seg_test32_table.html` (30 cell images: 3 full-width views + 2 zooms per scene).
Held-out scores: avg IoU 0.4417 / Dice 0.5916 — best scene4 (0.7189 / 0.8365), worst scene5 (0.1322 / 0.2335), where thin low-contrast markings are missed.

## Segmentation model test-set photo table (47-scene training)

`seg_test47_table.html` puts all 9 held-out scenes (scene6, scene7, scene9, scene13, scene26, scene32, scene34, scene38, scene39) side by side as input / corrected ground-truth overlay / model prediction overlay, plus a second table of native-resolution 600x400 crops of the busiest corrected-paint window; cell images live in `examples/seg_test47_cells/`.
Table file: `examples/seg_test47_table.html` (45 cell images: 3 full-width views + 2 zooms per scene).
Held-out scores: avg IoU 0.5292 / Dice 0.6826 — best scene38 (0.8004 / 0.8892), worst scene7 (0.3248 / 0.4904), where thin low-contrast markings are missed.
