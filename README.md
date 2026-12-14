# PaintCheck ML

Pipeline for extracting road paint condition from satellite and close-up imagery.

## Pipeline

```
  ┌─────────┐       ┌─────────────┐       ┌─────────────┐       ┌─────────────┐
  │         │       │             │       │             │       │             │
  │  Input  ├──────▶│    Road     ├──────▶│    Paint    ├──────▶│  Condition  │
  │         │       │ Extraction  │       │ Detection   │       │ Assessment  │
  │         │       │             │       │             │       │             │
  └─────────┘       └─────────────┘       └─────────────┘       └─────────────┘
                      GeoDeep ONNX        brightness gates      wear ladder
                      + auto-scale        + shape/shadow/AI     + % remaining
                      + cleanup           + LaMa inpainting
```

## How it works

### Stage 1 — Road Extraction
- GeoDeep ONNX segmentation model finds road pixels
- Auto-scale selection: tries 4 zoom levels, picks the one producing the cleanest mask
- Resolution-proportional cleanup (vegetation gate, bright-surface gate, morphology, hole fill)

### Stage 2 — Paint Detection
- Adaptive brightness gates: top 15% brightest road pixels as candidates
- Local contrast (top-hat): paint is thin and bright against asphalt
- Saturation gate: paint is white/gray, not colored
- Vehicle rejection: cars cast dark shadow rings; flat paint doesn't
- Curb/edge rejection: bright bands hugging the mask boundary
- **Segmentation model:** U-Net (smp) with pretrained ResNet34 encoder (ImageNet) — trained on 31 closeup scenes, val IoU 0.75, test avg IoU 0.71
- **LaMa inpainting model:** removes detected paint and reconstructs the asphalt underneath — iterative (up to 3 residual passes) until no paint-like pixels remain

### Stage 3 — AI Correction
- Vision agent reviews every detected component
- Removes provably-not-paint (shadow-ringed vehicles, tiny specks)
- Recovers missed paint (bright thin structures the gates overlooked)

### Stage 4 — Segmentation Model
- U-Net with pretrained ResNet34 encoder (ImageNet)
- Trains on AI-corrected ground-truth masks
- 31 closeup scenes, 80/20 split
- Current: val IoU 0.75, test avg IoU 0.71

### Stage 5 — Condition Assessment (wear ladder)
- LaMa-inpainted clean base + model's predicted paint mask
- 5 levels: 0% / 25% / 50% / 75% / 100% paint
- Exact pixel labels — the model learns to output "how much paint remains"

## Repo structure

```
PaintCheck_ML/
├── road_geodeep.py              # GeoDeep ONNX road model
├── requirements.txt
├── experiments/
│   ├── road_auto2.py            # road extraction pipeline
│   ├── paint_final.py           # paint detection + inpainting pipeline
│   ├── eval_paint.py            # scoring tool
│   ├── REPORT.md                # full experimental history
│   └── seg/
│       ├── build_dataset.py     # image-level split, paint-preferring crops
│       ├── train_seg.py         # U-Net trainer (GPU, smp)
│       ├── predict_paint.py     # full-image inference
│       ├── label_assist.py      # AI correction tool
│       ├── annotations/         # 31 closeup scenes with corrected masks
│       └── wear_ladder/         # 5-level synthetic wear data
└── examples/                    # comparison evidence + HTML tables
```

## Quick start

```bash
# Install
pip install -r requirements.txt

# Road + paint extraction
cd experiments
python paint_final.py <image> <outdir>

# Train the segmentation model
cd seg
python build_dataset.py
python train_seg.py
python predict_paint.py <tag>
```
