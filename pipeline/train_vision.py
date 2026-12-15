#!/usr/bin/env python
"""Fine-tune PaintVisionModel on the wear-ladder dataset.

Dataset layout::

    pipeline/seg/wear_ladder/<scene>/<stem>_pct<PCT:03d>.png
    pipeline/seg/annotations/<scene>/<stem>_roadmask.png

Every paint level (000/025/050/075/100) of every scene is one training pair;
the label is the percentage (0-100).  Scenes are split train/val 80/20 with a
seeded shuffle (rng 42), so all five levels of a scene stay on one side.

Usage::

    python pipeline/train_vision.py
    python pipeline/train_vision.py --model convnext_tiny.fb_in22k --epochs 30 \
        --batch 16 --lr 1e-4 --device auto
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from torch.utils.data import DataLoader, Dataset  # noqa: E402

from vision_regressor import (  # noqa: E402
    DEFAULT_MODEL_NAME,
    PaintVisionModel,
    _resolve_device,
    describe_device,
)

WEAR_DIR = REPO_ROOT / "pipeline" / "seg" / "wear_ladder"
ANN_DIR = REPO_ROOT / "pipeline" / "seg" / "annotations"
CHECKPOINT_PATH = REPO_ROOT / "checkpoints" / "vision.pt"
IMG_SIZE = 224
PCT_VALUES = (0, 25, 50, 75, 100)


def _parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train PaintVisionModel on the wear-ladder paint levels."
    )
    parser.add_argument("--model", default=DEFAULT_MODEL_NAME, help="timm model name")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument(
        "--device",
        choices=["auto", "cuda", "cpu"],
        default="auto",
        help="device preference (default: auto)",
    )
    return parser.parse_args(argv)


def discover_pairs():
    """Map scene name -> list of (image_path, roadmask_path, pct)."""
    scenes = {}
    for scene_dir in sorted(p for p in WEAR_DIR.iterdir() if p.is_dir()):
        pairs = []
        for pct in PCT_VALUES:
            suffix = f"_pct{pct:03d}.png"
            for img_path in sorted(scene_dir.glob(f"*{suffix}")):
                if img_path.name.endswith("_mask.png"):
                    continue
                stem = img_path.name[: -len(suffix)]
                mask_path = ANN_DIR / scene_dir.name / f"{stem}_roadmask.png"
                if not mask_path.is_file():
                    print(f"[skip] missing road mask: {mask_path}")
                    continue
                pairs.append((img_path, mask_path, pct))
        if pairs:
            scenes[scene_dir.name] = pairs
        else:
            print(f"[skip] no usable pairs in scene {scene_dir.name}")
    return scenes


def split_scenes(scenes):
    """Seeded 80/20 image-level split; all levels of a scene go together."""
    names = sorted(scenes)
    random.Random(42).shuffle(names)
    n_val = max(1, int(0.2 * len(names)))
    return names[n_val:], names[:n_val]


class WearLadderDataset(Dataset):
    """Preprocessed 4-channel inputs with percentage labels."""

    def __init__(self, pairs, model: PaintVisionModel):
        self.samples = []
        for img_path, mask_path, pct in pairs:
            chip = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
            mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
            if chip is None:
                raise FileNotFoundError(f"could not read image: {img_path}")
            if mask is None:
                raise FileNotFoundError(f"could not read mask: {mask_path}")
            chw = model.preprocess(chip, mask)
            self.samples.append((chw, np.float32(pct)))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        chw, label = self.samples[index]
        return torch.from_numpy(chw), torch.tensor(label, dtype=torch.float32)


def evaluate(model, loader, device) -> float:
    model.eval()
    total, count = 0.0, 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            preds = torch.sigmoid(model(x).reshape(-1)) * 100.0
            total += float((preds - y).abs().sum().item())
            count += int(y.numel())
    return total / max(1, count)


def main(argv=None) -> int:
    args = _parse_args(argv)
    device = _resolve_device(args.device)

    scenes = discover_pairs()
    if not scenes:
        print("error: no wear-ladder pairs found", file=sys.stderr)
        return 1
    train_names, val_names = split_scenes(scenes)
    print(f"scenes    : {len(scenes)} total (train={len(train_names)}, val={len(val_names)})")
    print(f"train     : {train_names}")
    print(f"val       : {val_names}")

    model = PaintVisionModel(model_name=args.model, img_size=IMG_SIZE, pretrained=True)
    model.to(device)
    print(f"[model] {model.model_name} | device={describe_device(device)}")

    train_pairs = [pair for name in train_names for pair in scenes[name]]
    val_pairs = [pair for name in val_names for pair in scenes[name]]
    train_loader = DataLoader(
        WearLadderDataset(train_pairs, model), batch_size=args.batch, shuffle=True
    )
    val_loader = DataLoader(
        WearLadderDataset(val_pairs, model), batch_size=args.batch, shuffle=False
    )
    print(f"pairs     : train={len(train_pairs)}, val={len(val_pairs)}")

    criterion = nn.L1Loss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    best_mae = float("inf")
    best_epoch = -1
    history = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        total, count = 0.0, 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            preds = torch.sigmoid(model(x).reshape(-1)) * 100.0
            loss = criterion(preds, y)
            loss.backward()
            optimizer.step()
            total += float(loss.item()) * int(y.numel())
            count += int(y.numel())

        train_mae = total / max(1, count)
        val_mae = evaluate(model, val_loader, device)
        history.append({"epoch": epoch, "train_mae": train_mae, "val_mae": val_mae})
        print(f"epoch {epoch:03d}/{args.epochs} | train_mae={train_mae:.3f} | val_mae={val_mae:.3f}")

        if val_mae < best_mae:
            best_mae = val_mae
            best_epoch = epoch
            CHECKPOINT_PATH.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "model_name": model.model_name,
                    "img_size": IMG_SIZE,
                    "in_chans": 4,
                    "norm_mean": list(model.norm_mean),
                    "norm_std": list(model.norm_std),
                    "state_dict": model.state_dict(),
                    "best_val_mae": best_mae,
                    "best_epoch": best_epoch,
                    "history": history,
                },
                CHECKPOINT_PATH,
            )

    print(f"best val MAE: {best_mae:.3f} (epoch {best_epoch})")
    print(f"checkpoint  : {CHECKPOINT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
