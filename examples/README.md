# PaintCheck pipeline - examples

## Pipeline inputs (10, 17)

| File | What it is |
|---|---|
| 10_input_junction_zoom19.png | INPUT (junction) - zoom-19 hazy satellite scene. |
| 17_input_boulevard_zoom20.png | INPUT (boulevard) - zoom-20 sunlit satellite scene. |

These are the two source scenes used by every example below. Road and paint stages are run with:

    .venv/bin/python experiments/road_auto2.py <image> <outdir>
    .venv/bin/python experiments/paint_final.py <image> <outdir>

## v21 pipeline results (24-35)

v21 replaces per-image classical calibration with a learned + adaptive stack: **auto-scale road extraction** (tile-level scale search picks the road scale per image instead of a hard-coded value) + **adaptive paint gates** (TP/gray/saturation gates fit per scene rather than fixed constants) + **LaMa inpainting** for the paint-free base + **precision trim** (final precision pass that drops low-confidence residual paint). Evaluated against the vehicle-free candidate set: **junction recall 88.5% / precision_c 58.1%**, **boulevard recall 91.5% / precision_c 51.4%**. CNN refinement retired — final classical pipeline; numbers below are the final configuration.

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

## Threshold comparison grid (69)

5x3 (top 30% to top 10%) sweep of the brightness-bar cut, one cell per combination: rows = top 30% / 25% / 20% / 15% / 10% of the brightness bar, columns = scene3 / scene4 / scene5, cyan = pixels classified as paint (`69_threshold_comparison_grid.png`). Top 15% is the selected setting — it keeps scene3 recall at 93.0% versus 70.9% (top 20%) and 88.2% (top 10%) while still trimming false positives.

## Segmentation model test-set photo table (32-scene training)

`seg_test32_table.html` puts all 6 held-out scenes (scene4, scene5, scene9, scene15, scene26, scene27) side by side as input / corrected ground-truth overlay / model prediction overlay, plus a second table of native-resolution 600x400 crops of the busiest corrected-paint window; cell images live in `examples/seg_test32_cells/`.
Table file: `examples/seg_test32_table.html` (30 cell images: 3 full-width views + 2 zooms per scene).
Held-out scores: avg IoU 0.4417 / Dice 0.5916 — best scene4 (0.7189 / 0.8365), worst scene5 (0.1322 / 0.2335), where thin low-contrast markings are missed.

## Segmentation model test-set photo table (47-scene training)

`seg_test47_table.html` puts all 9 held-out scenes (scene6, scene7, scene9, scene13, scene26, scene32, scene34, scene38, scene39) side by side as input / corrected ground-truth overlay / model prediction overlay, plus a second table of native-resolution 600x400 crops of the busiest corrected-paint window; cell images live in `examples/seg_test47_cells/`.
Table file: `examples/seg_test47_table.html` (45 cell images: 3 full-width views + 2 zooms per scene).
Held-out scores: avg IoU 0.5292 / Dice 0.6826 — best scene38 (0.8004 / 0.8892), worst scene7 (0.3248 / 0.4904), where thin low-contrast markings are missed.

## 63-scene test set comparison

`seg_test63_table.html` puts all 12 held-out scenes (scene9, scene13, scene15, scene25, scene26, scene31, scene34, scene35, scene43, scene46, scene56, scene57) side by side as input / corrected ground-truth overlay / model prediction overlay, plus a second table of native-resolution 600x400 crops of the busiest corrected-paint window; cell images live in `examples/seg_test63_cells/`.
Table file: `examples/seg_test63_table.html` (60 cell images: 3 full-width views + 2 zooms per scene).
Held-out scores: avg IoU 0.4907 / Dice 0.6457 — best scene57 (0.7631 / 0.8656), worst scene26 (0.3087 / 0.4717).

## Closeup-only model test results (31 scenes)

`seg_closeup_table.html` puts all 6 held-out closeup scenes (scene40, scene49, scene56, scene58, scene59, scene63) side by side as input / corrected ground-truth overlay / model prediction overlay, plus a second table of native-resolution 600x400 crops of the busiest corrected-paint window; cell images live in `examples/seg_closeup_cells/`.
Table file: `examples/seg_closeup_table.html` (30 cell images: 3 full-width views + 2 zooms per scene).
Held-out scores: avg IoU 0.7073 / Dice 0.8265 — best scene49 (0.7803 / 0.8766), worst scene40 (0.6101 / 0.7578).
