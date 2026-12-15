# Segmentation training kit

Small, plain-torch kit that learns to predict the "paint" mask from a
`roads_only` image. Only `cv2`, `numpy` and `torch` are used.

All commands are run from `experiments/seg/` with the repo venv python
(`../../.venv/bin/python`, or an activated venv).

Prerequisites (one-time): install the segmentation library into a local folder
and put it on the path for both train and predict:

```bash
pip install --target ../seg/smp_libs segmentation-models-pytorch
PYTHONPATH=$PWD/smp_libs python train_seg.py    # same prefix for predict
```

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
fix it with a plain brush: **white = paint (markings you confirm are paint)**,
**black = everything else (cars, curbs, asphalt, noise the auto-detector got
wrong)**. Keep `<stem>_overlay.png` open next to it as the
reference of what the auto-detector did.

Save the result as `<stem>_paintmask_corrected.png` **in the same folder**.
Do not overwrite the original `_paintmask.png`.

## 3. Build the dataset

```bash
python build_dataset.py
```

Cuts overlapping 256×256 crops where at least 20% of the crop is road, and
writes pairs to `dataset/train/{img,mask}/`. A deterministic 15% goes to
`dataset/val/`. Corrected masks are used when present; otherwise the auto
mask is used and a warning is printed.

## 4. Train

```bash
python train_seg.py
```

Tiny CPU U-Net, BCE + soft Dice, 20 epochs. Prints train/val loss and val IoU
per epoch and keeps the best model in `runs/unet_best.pt`.
The encoder is ResNet34 pretrained on ImageNet (it already transfers edges and
textures); only the decoder and head are trained on our masks.

## 5. Predict on a scene

```bash
python predict_paint.py <tag>
```

Writes `runs/<tag>_pred_mask.png` and `runs/<tag>_pred_overlay.png`, then
prints pixel IoU and Dice. Those numbers are only real ground truth if a
`<stem>_paintmask_corrected.png` exists; otherwise they are reported as
`vs AUTO mask (not human GT)`.

## AI-assisted correction

When a scene is too busy to fix panel-by-panel, let a vision model do the first
pass and use the overlay only to check it:

```bash
python label_assist.py <tag>
```

It writes two sheets into `runs/`:

- `runs/<tag>_suspicion.png` — every component of the auto mask tinted by the
  heuristic's suspicion class (junk = red, check = yellow, paint = green),
  with component ids.
- `runs/<tag>_contact.png` — 2×-zoom crops of the 40 largest components, one
  cell per component, so a model (or you) can judge them up close.

A vision review of those two sheets sets the drop policy — which components are
junk, which are keepers. The verdict application then writes the corrected
mask. The junction scene keeps **both** masks so they can be compared side by
side: the manual `_paintmask_corrected.png` and the AI `_paintmask_ai.png`.
