# Segmentation training kit

Small, plain-torch kit that learns to predict the "paint" mask from a
`roads_only` image. Only `cv2`, `numpy` and `torch` are used.

All commands are run from `experiments/seg/` with the repo venv python
(`../../.venv/bin/python`, or an activated venv).

## 1. Export labels (once)

```bash
python prep_labels.py
```

For each scene tag this copies the freshest pipeline outputs from
`experiments/out/` into `seg/annotations/<tag>/`:

- `<stem>_roads_only.png`  – model input
- `<stem>_paintmask.png`   – auto-detected paint mask (the starting label)
- `<stem>_roadmask.png`    – used to decide which crops are worth keeping
- `<stem>_overlay.png`     – visual reference: auto mask tinted cyan

It prints which output folder (`final24` / `final23` / `thr_p85`) each tag
came from.

## 2. Correct the masks by hand

Open `<stem>_paintmask.png` in any paint editor (GIMP, Krita, Photopea) and
fix it with a plain brush: **white = paint** (graffiti/tags you want removed),
**black = not paint**. Keep `<stem>_overlay.png` open next to it as the
reference of what the auto-detector did.

Save the result as `<stem>_paintmask_corrected.png` **in the same folder**.
Do not overwrite the original `_paintmask.png`.

## 3. Build the dataset

```bash
python build_dataset.py
```

Cuts 256x256 crops (stride 256) where at least 20% of the crop is road, and
writes pairs to `dataset/train/{img,mask}/`. A deterministic 15% goes to
`dataset/val/`. Corrected masks are used when present; otherwise the auto
mask is used and a warning is printed.

## 4. Train

```bash
python train_seg.py
```

Tiny CPU U-Net, BCE + soft Dice, 5 epochs. Prints train/val loss and val IoU
per epoch and keeps the best model in `runs/unet_best.pt`.

## 5. Predict on a scene

```bash
python predict_paint.py <tag>
```

Writes `runs/<tag>_pred_mask.png` and `runs/<tag>_pred_overlay.png`, then
prints pixel IoU and Dice. Those numbers are only real ground truth if a
`<stem>_paintmask_corrected.png` exists; otherwise they are reported as
`vs AUTO mask (not human GT)`.
