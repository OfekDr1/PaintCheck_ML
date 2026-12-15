# PaintCheck ML

Pipeline for extracting road paint condition from satellite and close-up imagery.

## Pipeline

### Training (how the models were built)

```
  ┌──────────┐      ┌─────────────┐      ┌─────────────┐      ┌─────────────┐      ┌─────────────┐
  │          │      │             │      │             │      │             │      │             │
  │ Satellite├─────▶│   GeoDeep   ├─────▶│    U-Net    ├─────▶│    Wear     ├─────▶│  ConvNeXt   │
  │  Image   │      │    Road     │      │    Paint    │      │   Ladder    │      │  Training   │
  │          │      │ Extraction  │      │ Detection   │      │   0→100%    │      │             │
  └──────────┘      └─────────────┘      └─────────────┘      └─────────────┘      └─────────────┘
```

### End product (inference)

```
  ┌──────────┐      ┌─────────────┐      ┌─────────────┐
  │          │      │             │      │             │
  │ Satellite├─────▶│   GeoDeep   ├─────▶│  ConvNeXt   │
  │  Image   │      │    Road     │      │    Grade    │
  │          │      │ Extraction  │      │   0 → 100   │
  └──────────┘      └─────────────┘      └─────────────┘
```

## How it works

### Stage 1 — Road Extraction
- GeoDeep ONNX segmentation model finds road pixels
- Auto-scale selection: tries 4 zoom levels, picks the one producing the cleanest mask
- Resolution-proportional cleanup (vegetation gate, bright-surface gate, morphology, hole fill)

### Stage 2 — Paint Detection
- **Segmentation model:** U-Net (smp) with pretrained ResNet34 encoder (ImageNet) — the primary paint detector
- Trained on 31 closeup scenes with AI-corrected ground-truth masks, val IoU 0.75, test avg IoU 0.71
- **LaMa inpainting model:** removes detected paint and reconstructs the asphalt underneath — iterative (up to 3 residual passes) until no paint-like pixels remain

> Note: during development, classical brightness gates (top-15% threshold + shape/shadow filters) were used as a temporary bootstrap to generate training labels for the segmentation model. The trained model has since replaced this approach.

### Stage 3 — AI Correction
- Vision agent reviews every detected component
- Removes provably-not-paint (shadow-ringed vehicles, tiny specks)
- Recovers missed paint (bright thin structures the gates overlooked)

### Stage 4 — Segmentation Model
- U-Net with pretrained ResNet34 encoder (ImageNet)
- Trains on AI-corrected ground-truth masks
- 31 closeup scenes, 80/20 split
- Current: val IoU 0.75, test avg IoU 0.71

### Stage 5 — Paint Grading Model (ConvNeXt)
- ConvNeXt trained on the wear-ladder data (0-100% paint levels); at inference it takes the road-extracted image and outputs a paint condition score

## Repo structure

```
PaintCheck_ML/
├── README.md
├── requirements.txt
├── road_geodeep.py              # GeoDeep ONNX road model
├── pipeline/
│   ├── road_auto2.py            # road extraction
│   ├── paint_pipeline.py        # road extraction + U-Net paint + LaMa inpaint
│   ├── vision_regressor.py      # PaintVisionModel (ConvNeXt grader)
│   ├── train_vision.py          # ConvNeXt trainer
│   ├── REPORT.md                # full experimental history
│   ├── configs/
│   │   └── default.yaml
│   └── seg/
│       ├── prep_labels.py       # export editable masks
│       ├── build_dataset.py     # image-level split, paint-preferring crops
│       ├── train_seg.py         # U-Net trainer (GPU/CPU, smp)
│       ├── predict_paint.py     # full-image inference
│       ├── label_assist.py      # AI correction tool
│       ├── annotations/         # 31 closeup scenes with corrected masks
│       └── wear_ladder/         # 5-level synthetic wear data
├── examples/                    # comparison evidence + HTML tables
└── Presentation/
```

## Quick start

```bash
# Install
pip install -r requirements.txt

# Road + paint extraction
cd pipeline
python paint_pipeline.py <image> <outdir>

# Train the segmentation model
cd seg
python build_dataset.py
python train_seg.py
python predict_paint.py <tag>
```

## Fine-tuning on new photos

Drop new road photos into `pipeline/seg/annotations/` as new scene folders, then:

```bash
cd pipeline/seg
python build_dataset.py          # picks up all corrected masks
python train_seg.py --resume      # continues from your trained weights (gentle lr)
```

Use `--resume` to build on what the model already knows — don't retrain from scratch unless you want a fresh start.

## Model weights

Trained checkpoints are not committed (they exceed GitHub's file size limit):
- `pipeline/seg/runs/unet_best.pt` — U-Net paint detector (~98 MB)
- `checkpoints/vision.pt` — ConvNeXt paint grader (~107 MB)

Retrain locally: `cd pipeline/seg && python train_seg.py` (U-Net) or `cd pipeline && python train_vision.py` (ConvNeXt).

## Evaluation Metrics

### ConvNeXt Paint Grading Model (6 held-out test scenes)

- MAE: 6.85 points
- RMSE: 10.73 points
- Spearman ρ: 0.956
- MAE per wear band:
  - 0-20: 6.1
  - 20-40: 5.3
  - 40-60: 8.7
  - 60-80: 13.6
  - 80-100: 0.5
- Decision accuracy (threshold 50): 86.7%

### U-Net Paint Detection Model (6 held-out test scenes)

- Avg IoU: 0.707
- Avg Recall: 0.797
