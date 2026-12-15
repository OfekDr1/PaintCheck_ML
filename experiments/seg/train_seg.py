"""Train a ResNet34 U-Net to predict the paint mask from a roads-only image.

    python train_seg.py

Reads dataset/train and dataset/val (made by build_dataset.py), trains for a
few epochs on the CPU or GPU and saves the best model to runs/unet_best.pt.
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "dataset"
RUNS_DIR = HERE / "runs"

BATCH_SIZE = 8
EPOCHS = 30
LR = 1e-4
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ImageNet statistics: the encoder was pretrained with them.
IMG_MEAN = [0.485, 0.456, 0.406]
IMG_STD = [0.229, 0.224, 0.225]


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------
class PairDataset(Dataset):
    """PNG pairs: img/<name>.png and mask/<name>.png with the same name."""

    def __init__(self, img_dir, mask_dir):
        self.img_dir = Path(img_dir)
        self.mask_dir = Path(mask_dir)
        self.names = sorted(p.name for p in self.img_dir.glob("*.png"))

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        name = self.names[i]
        # cv2 reads BGR, so flip to RGB to match torchvision/u-net conventions.
        img = cv2.imread(str(self.img_dir / name), cv2.IMREAD_COLOR)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        mask = cv2.imread(str(self.mask_dir / name), cv2.IMREAD_GRAYSCALE)

        img = torch.from_numpy(img.astype(np.float32) / 255.0).permute(2, 0, 1)
        for c in range(3):
            img[c] = (img[c] - IMG_MEAN[c]) / IMG_STD[c]
        mask = torch.from_numpy(mask.astype(np.float32) / 255.0).unsqueeze(0)
        return img, mask


# --------------------------------------------------------------------------
# Loss: BCE (stable per-pixel) plus soft Dice (handles class imbalance).
# --------------------------------------------------------------------------
def soft_dice_loss(pred, target):
    smooth = 1.0
    inter = (pred * target).sum()
    return 1.0 - (2.0 * inter + smooth) / (pred.sum() + target.sum() + smooth)


def compute_loss(pred, target):
    # smp outputs logits; convert to probabilities once
    prob = torch.sigmoid(pred)
    bce = nn.functional.binary_cross_entropy(prob, target)
    return bce + soft_dice_loss(prob, target)


def iou_from_counts(inter, union):
    """Pixel IoU at threshold 0.5, from accumulated (pred & target, or) sums."""
    return inter / union if union > 0 else 0.0


@torch.no_grad()
def evaluate(model, loader):
    """Return (val loss, pixel IoU at threshold 0.5) over the whole split."""
    model.eval()
    total_loss, inter, union = 0.0, 0.0, 0.0
    for img, mask in loader:
        img, mask = img.to(DEVICE), mask.to(DEVICE)
        pred = model(img)
        total_loss += compute_loss(pred, mask).item() * len(img)
        pred_bin = torch.sigmoid(pred) > 0.5
        target_bin = mask > 0.5
        inter += (pred_bin & target_bin).sum().item()
        union += (pred_bin | target_bin).sum().item()
    return total_loss / len(loader.dataset), iou_from_counts(inter, union)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", action="store_true",
                        help="load runs/unet_best.pt instead of ImageNet")
    parser.add_argument("--lr", type=float, default=None,
                        help="learning rate (default 1e-4, or 1e-5 with --resume)")
    args = parser.parse_args()
    if args.lr is not None:
        lr = args.lr
    else:
        lr = 1e-5 if args.resume else LR

    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    print(f"device: {DEVICE}")

    train_set = PairDataset(DATA_DIR / "train" / "img",
                            DATA_DIR / "train" / "mask")
    val_set = PairDataset(DATA_DIR / "val" / "img", DATA_DIR / "val" / "mask")
    print(f"train pairs: {len(train_set)}  val pairs: {len(val_set)}")
    if len(train_set) == 0:
        print("No training pairs found - run build_dataset.py first.")
        return

    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True,
                              num_workers=0)
    val_loader = DataLoader(val_set, batch_size=BATCH_SIZE, shuffle=False,
                            num_workers=0)

    import segmentation_models_pytorch as smp

    if args.resume:
        model = smp.Unet(encoder_name="resnet34", encoder_weights=None,
                         in_channels=3, classes=1).to(DEVICE)
        model.load_state_dict(torch.load(str(RUNS_DIR / "unet_best.pt"),
                                         map_location=DEVICE))
        print("resumed from runs/unet_best.pt")
        print(f"fine-tuning from checkpoint (lr={lr:.1e})")
    else:
        # pretrained on ImageNet; our labels only teach which features are paint
        model = smp.Unet(encoder_name="resnet34", encoder_weights="imagenet",
                         in_channels=3, classes=1).to(DEVICE)
        print(f"training from ImageNet (fresh) (lr={lr:.1e})")
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    best_iou, best_epoch, epochs_run = -1.0, 0, 0
    for epoch in range(1, EPOCHS + 1):
        model.train()
        running = 0.0
        inter, union = 0.0, 0.0
        for img, mask in train_loader:
            img, mask = img.to(DEVICE), mask.to(DEVICE)
            optimizer.zero_grad()
            pred = model(img)
            loss = compute_loss(pred, mask)
            loss.backward()
            optimizer.step()
            running += loss.item() * len(img)
            # Same 0.5-threshold IoU as evaluate(), on the training batches.
            with torch.no_grad():
                pred_bin = torch.sigmoid(pred) > 0.5
                target_bin = mask > 0.5
                inter += (pred_bin & target_bin).sum().item()
                union += (pred_bin | target_bin).sum().item()
        train_loss = running / len(train_set)
        train_iou = iou_from_counts(inter, union)

        if len(val_set) > 0:
            val_loss, val_iou = evaluate(model, val_loader)
        else:
            val_loss, val_iou = float("nan"), 0.0  # nothing to validate on
        epochs_run = epoch
        print(f"epoch {epoch}/{EPOCHS}  train loss {train_loss:.4f}  "
              f"train IoU {train_iou:.4f}  val loss {val_loss:.4f}  "
              f"val IoU {val_iou:.4f}")

        if val_iou > best_iou:
            best_iou, best_epoch = val_iou, epoch
            torch.save(model.state_dict(), str(RUNS_DIR / "unet_best.pt"))

    print(f"best val IoU {best_iou:.4f} (epoch {best_epoch}), "
          f"epochs run {epochs_run}; model saved to runs/unet_best.pt")


if __name__ == "__main__":
    main()
