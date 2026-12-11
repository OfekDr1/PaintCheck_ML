# PaintCheck — Classical Road-Extraction & Paint-Inpainting Study

Workspace: `~/paintcheck_exp` (persistent; `/tmp` proved volatile across reboots).
The repository `/home/liran/Projects/PaintCheck_ML` was **never modified** and nothing was pushed.

## Goal
Raise two stages to their practical ceiling with **general algorithms** (no per-photo constants):
1. Road extraction from satellite imagery.
2. Paint extraction + inpainting (removal) on the extracted roads.
Evaluated on the two provided scenes: junction (~16 cm/px, hazy) and boulevard (~8–10 cm/px, sunlit).

## Road extraction (`road_auto2.py`)
- **Auto-scale selection** (the key transfer fix): the GeoDeep roads model was trained at 21 cm/px.
  Candidates `[0.5, 0.75, 1.0, 1.5]` are scored unsupervised:
  `score = coverage · (1 − small_area%/100) / (1 + ncomp/100)`
  (rewards coverage, punishes fragmentation/speckle). Selected **0.5 on both scenes** —
  the boulevard failure in the old pipeline was purely a wrong-scale artifact.
- Physics gates: vegetation HSV gate (35≤H≤85, S≥70 | S≥110), bright-surface gate
  (`bg51>135 & gray>125`).
- Resolution-proportional cleanup (all sizes `∝ diag`): open `0.003·diag`, close `0.006·diag`,
  hole-fill cap `0.0025·diag²`, prune `< (0.01·diag)²`, thin-structure removal
  (`max dist < 0.0035·diag`), median smoothing.
- Rejected experiments (recorded): multi-scale probability fusion (worse: 72–83 comps vs 41–52),
  wider opening (broke the boulevard ring road), skeleton pruning (bit into junctions).

| metric | junction old → new | boulevard old → new |
|---|---|---|
| coverage | 33.2% → 27.2% (less inflated) | 34.2% → 25.2% (less inflated) |
| components | 22 → 17 | 26 → 19 |
| roughness (perimeter/√area) | 11.35 → 10.35 | 10.56 → 8.46 |
| speckle <2000 px share | 1.24% → 1.37% | 2.29% → 2.14% |

Known semantic limits (documented, not fixable classically): parking aisles and park paths
are labelled "road" by the off-the-shelf model.

## Paint extraction (`paint_final.py`)
- No absolute constants: thresholds derive from per-image road-pixel percentiles —
  `gray_thr = p50+0.35·(p99−p50)`, `tophat_thr = max(12, 0.30·p90)`, `sat_thr = p90_S`.
  Junction: 131.95 / 12.90 / 64.0. Boulevard: 151.95 / 16.20 / 38.0.
- **Masked-background ratio gate** (`gray > 1.15·bg`, bg = normalized blur computed only over
  non-paint-candidate pixels) — removes cars, curbs and dirt while keeping wide crosswalk interiors.
- Canny-style **hysteresis growth** (weak gates 0.55·tophat_thr etc., boundary band excluded).
- Shape prior: paint is thin/elongated — drops fat compact components (vehicles), fat fill>0.7 blobs,
  and too-thick bodies.
- Result: junction **7.52%** of road pixels; boulevard **4.95%** (all crosswalks, dashes, stop lines,
  edge lines captured; cars/park/park-noise rejected).

## Inpainting
Benchmark (16 synthetic 24×24 asphalt holes, ground truth known):

| image | TELEA r7 PSNR/SSIM | LaMa PSNR/SSIM |
|---|---|---|
| junction | 19.86 / 0.8311 | **38.98 / 0.9612** |
| boulevard | 20.48 / 0.7498 | **36.47 / 0.9281** |

Chosen backend: **LaMa** (crop-safe: output padded to multiples of 8 and cropped back).
**Iterative residual cleanup** (re-detect leftover paint on the result, re-inpaint, up to 3 passes,
stop <0.5% road):
- junction: 2.38% → 1.48% → **1.05%** road residual (3 passes)
- boulevard: 0.68% → **0.17%** road residual (2 passes)
Texture continuity paint-region vs ring: **1.024** (junction) / **1.046** (boulevard) → no visible seam.
Independent verification (original-image thresholds, whole image): 3.48% / 2.90% "paint-like" pixels,
dominated by bright non-paint surfaces (parking paint, curbs), continuity intact.

## Reproduction
```
cd ~/paintcheck_exp
export PYTHONPATH=$HOME/paintcheck_exp/lama_libs
PY=/home/liran/Projects/PaintCheck_ML/.venv/bin/python
$PY paint_final.py /home/liran/Projects/PaintCheck_ML/examples/10_input_junction_zoom19.png  ~/paintcheck_exp/final6/junction   [--inpaint telea]
$PY paint_final.py /home/liran/Projects/PaintCheck_ML/examples/17_input_boulevard_zoom20.png ~/paintcheck_exp/final6/boulevard  [--inpaint telea]
$PY make_montage.py && $PY verify_inpaint.py
```

## Evidence index
- `evidence_junction.png`, `evidence_boulevard.png` — 2×2 input / roads_only / paint_overlay / no_paint
- `verify/*_inpaint_zoom.png` — 4× zoom of busiest paint areas after inpainting
- `final6/<tag>/` — `_roadmask, _roads_only, _paintmask, _paint_overlay, _paint_only, _no_paint_pass1, _no_paint, _residualmask`
- `scales/` no longer needed at runtime (auto-scale reproduces it); earlier scale sweep used 6 scales × 2 scenes.
