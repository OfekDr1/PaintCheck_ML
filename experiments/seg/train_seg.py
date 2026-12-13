"""Train a small U-Net to predict the paint mask from a roads-only image.

    python train_seg.py

Reads dataset/train and dataset/val (made by build_dataset.py), trains for a
few epochs on the CPU and saves the best model to runs/unet_best.pt.
The model is deliberately tiny: this is a smoke-test kit, not a benchmark.
"""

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
EPOCHS = 5
LR = 1e-3
DEVICE = "cpu"


# --------------------------------------------------------------------------
# Model: plain U-Net written out step by step so it is easy to follow.
# --------------------------------------------------------------------------
class DoubleConv(nn.Module):
    """Two 3x3 convolutions, each followed by ReLU."""

    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class UNet(nn.Module):
    def __init__(self):
        super().__init__()
        # Encoder: 4 levels, each halving the spatial size (except the last).
        self.down1 = DoubleConv(3, 16)
        self.down2 = DoubleConv(16, 32)
        self.down3 = DoubleConv(32, 64)
        self.down4 = DoubleConv(64, 128)  # bottleneck, stays at 1/8 resolution
        self.pool = nn.MaxPool2d(2)

        # Decoder: upsample, glue the matching encoder skip on, then convolve.
        self.up3 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.conv3 = DoubleConv(64 + 64, 64)
        self.up2 = nn.ConvTranspose2d(64, 32, 2, stride=2)
        self.conv2 = DoubleConv(32 + 32, 32)
        self.up1 = nn.ConvTranspose2d(32, 16, 2, stride=2)
        self.conv1 = DoubleConv(16 + 16, 16)

        self.out = nn.Conv2d(16, 1, 1)  # 1x1 conv -> 1 logit per pixel

    def forward(self, x):
        d1 = self.down1(x)                      # 1/1
        d2 = self.down2(self.pool(d1))          # 1/2
        d3 = self.down3(self.pool(d2))          # 1/4
        d4 = self.down4(self.pool(d3))          # 1/8

        u3 = self.conv3(torch.cat([self.up3(d4), d3], dim=1))
        u2 = self.conv2(torch.cat([self.up2(u3), d2], dim=1))
        u1 = self.conv1(torch.cat([self.up1(u2), d1], dim=1))
        return torch.sigmoid(self.out(u1))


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
    bce = nn.functional.binary_cross_entropy(pred, target)
    return bce + soft_dice_loss(pred, target)


@torch.no_grad()
def evaluate(model, loader):
    """Return (val loss, pixel IoU at threshold 0.5) over the whole split."""
    model.eval()
    total_loss, inter, union = 0.0, 0.0, 0.0
    for img, mask in loader:
        pred = model(img)
        total_loss += compute_loss(pred, mask).item() * len(img)
        pred_bin = pred > 0.5
        target_bin = mask > 0.5
        inter += (pred_bin & target_bin).sum().item()
        union += (pred_bin | target_bin).sum().item()
    iou = inter / union if union > 0 else 0.0
    return total_loss / len(loader.dataset), iou


def main():
    RUNS_DIR.mkdir(parents=True, exist_ok=True)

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

    model = UNet().to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    best_iou, best_epoch, epochs_run = -1.0, 0, 0
    for epoch in range(1, EPOCHS + 1):
        model.train()
        running = 0.0
        for img, mask in train_loader:
            img, mask = img.to(DEVICE), mask.to(DEVICE)
            optimizer.zero_grad()
            loss = compute_loss(model(img), mask)
            loss.backward()
            optimizer.step()
            running += loss.item() * len(img)
        train_loss = running / len(train_set)

        if len(val_set) > 0:
            val_loss, val_iou = evaluate(model, val_loader)
        else:
            val_loss, val_iou = float("nan"), 0.0  # nothing to validate on
        epochs_run = epoch
        print(f"epoch {epoch}/{EPOCHS}  train loss {train_loss:.4f}  "
              f"val loss {val_loss:.4f}  val IoU {val_iou:.4f}")

        if val_iou > best_iou:
            best_iou, best_epoch = val_iou, epoch
            torch.save(model.state_dict(), str(RUNS_DIR / "unet_best.pt"))

    print(f"best val IoU {best_iou:.4f} (epoch {best_epoch}), "
          f"epochs run {epochs_run}; model saved to runs/unet_best.pt")


if __name__ == "__main__":
    main()
