#!/usr/bin/env python
"""ConvNeXt data-scaling experiment on the wear-ladder dataset.

Trains a fresh ImageNet-pretrained PaintVisionModel from scratch for each
training-scene fraction in SCENE_FRACTIONS while holding the seeded validation
split fixed. Writes ``pipeline/data_scaling_results.json`` and an inline
CSS/SVG report at ``pipeline/data_scaling_report.html``.

Usage::

    python pipeline/data_scaling_experiment.py --epochs 30 --batch 16 \
        --lr 1e-4 --device auto
"""

from __future__ import annotations

import argparse
import html
import json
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
    DEFAULT_MODEL_NAME, PaintVisionModel, _resolve_device, describe_device,
)

WEAR_DIR = REPO_ROOT / "pipeline" / "seg" / "wear_ladder"
ANN_DIR = REPO_ROOT / "pipeline" / "seg" / "annotations"
JSON_PATH = REPO_ROOT / "pipeline" / "data_scaling_results.json"
HTML_PATH = REPO_ROOT / "pipeline" / "data_scaling_report.html"
IMG_SIZE = 224
PCT_VALUES = (0, 25, 50, 75, 100)
SCENE_FRACTIONS = [0.2, 0.4, 0.6, 0.8, 1.0]
WEAR_BANDS = [(0, 20), (20, 40), (40, 60), (60, 80), (80, 100)]
LINE_COLORS = ["#2563eb", "#16a34a", "#d97706", "#dc2626", "#7c3aed"]
RNG_SEED = 42


def _parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ConvNeXt data-scaling experiment.")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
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
    """Fixed seeded 80/20 scene split; returns (full_train_pool, val_names)."""
    names = sorted(scenes)
    random.Random(RNG_SEED).shuffle(names)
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
            self.samples.append((model.preprocess(chip, mask), np.float32(pct)))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        chw, label = self.samples[index]
        return torch.from_numpy(chw), torch.tensor(label, dtype=torch.float32)


def evaluate_mae(model, loader, device) -> float:
    model.eval()
    total, count = 0.0, 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            preds = torch.sigmoid(model(x).reshape(-1)) * 100.0
            total += float((preds - y).abs().sum().item())
            count += int(y.numel())
    return total / max(1, count)


def predict_samples(model, samples, device, batch_size=32):
    """Return (true, pred) arrays for all preprocessed samples."""
    model.eval()
    trues, preds = [], []
    with torch.no_grad():
        for start in range(0, len(samples), batch_size):
            chunk = samples[start : start + batch_size]
            x = torch.stack([torch.from_numpy(s[0]) for s in chunk]).to(device)
            out = torch.sigmoid(model(x).reshape(-1)) * 100.0
            trues.append(np.array([s[1] for s in chunk], dtype=np.float64))
            preds.append(out.cpu().numpy().astype(np.float64))
    return np.concatenate(trues), np.concatenate(preds)


def _rankdata(values):
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=np.float64)
    ranks[order] = np.arange(1, len(values) + 1, dtype=np.float64)
    return ranks


def compute_metrics(y_true, y_pred):
    errors = y_pred - y_true
    if len(y_true) > 1 and np.std(y_true) > 0 and np.std(y_pred) > 0:
        spearman = float(np.corrcoef(_rankdata(y_true), _rankdata(y_pred))[0, 1])
    else:
        spearman = 0.0
    band_mae = {}
    for lo, hi in WEAR_BANDS:
        mask = ((y_true >= lo) if lo == 0 else (y_true > lo)) & (y_true <= hi)
        band_mae[f"{lo}-{hi}"] = (
            float(np.mean(np.abs(errors[mask]))) if np.any(mask) else float("nan")
        )
    return {
        "mae": float(np.mean(np.abs(errors))),
        "rmse": float(np.sqrt(np.mean(errors ** 2))),
        "spearman": spearman,
        "decision_acc": float(np.mean((y_pred >= 50.0) == (y_true >= 50.0))),
        "band_mae": band_mae,
        "n_val_pairs": int(len(y_true)),
    }


def train_fraction(scenes, train_names, val_names, args, device):
    model = PaintVisionModel(model_name=DEFAULT_MODEL_NAME, img_size=IMG_SIZE,
                             pretrained=True)
    model.to(device)
    train_pairs = [pair for name in train_names for pair in scenes[name]]
    val_pairs = [pair for name in val_names for pair in scenes[name]]
    train_ds = WearLadderDataset(train_pairs, model)
    val_ds = WearLadderDataset(val_pairs, model)
    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch, shuffle=False)

    criterion = nn.L1Loss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(torch.sigmoid(model(x).reshape(-1)) * 100.0, y)
            loss.backward()
            optimizer.step()
        val_mae = evaluate_mae(model, val_loader, device)
        history.append(val_mae)
        print(f"  epoch {epoch:03d}/{args.epochs} | val_mae={val_mae:.3f}")

    y_true, y_pred = predict_samples(model, val_ds.samples, device)
    return {
        "n_train_scenes": len(train_names),
        "n_train_pairs": len(train_pairs),
        "n_val_scenes": len(val_names),
        "n_val_pairs": len(val_pairs),
        "train_scenes": list(train_names),
        "val_scenes": list(val_names),
        "history": history,
        "metrics": compute_metrics(y_true, y_pred),
    }


# ---------------------------- HTML report ---------------------------- #
def _svg_chart(series, x_labels, title, y_label, width=640, height=320):
    """Render overlaid lines. series = [(label, values, color), ...]."""
    left, right, top, bottom = 60, 20, 30, 45
    pw, ph = width - left - right, height - top - bottom
    vals = [v for _, vs, _ in series for v in vs if v == v]
    ymin, ymax = (min(vals), max(vals)) if vals else (0.0, 100.0)
    pad = max(1.0, (ymax - ymin) * 0.1)
    ymin, ymax = max(0.0, ymin - pad), max(ymax + pad, ymin + 1.0)
    n = len(x_labels)
    xs = [left + (pw * i / max(1, n - 1) if n > 1 else pw / 2) for i in range(n)]
    yp = lambda v: top + ph * (1.0 - (v - ymin) / (ymax - ymin))
    p = [
        f'<svg viewBox="0 0 {width} {height}" width="100%" '
        f'aria-label="{html.escape(title)}">',
        f'<rect width="{width}" height="{height}" fill="#fff"/>',
        f'<text x="{width / 2}" y="20" text-anchor="middle" font-size="14" '
        f'font-weight="600" fill="#111827">{html.escape(title)}</text>',
    ]
    for i in range(5):
        v = ymin + (ymax - ymin) * i / 4
        y = yp(v)
        p.append(f'<line x1="{left}" y1="{y:.1f}" x2="{left + pw}" y2="{y:.1f}" '
                 f'stroke="#e5e7eb"/>')
        p.append(f'<text x="{left - 8}" y="{y + 4:.1f}" text-anchor="end" '
                 f'font-size="11" fill="#4b5563">{v:.1f}</text>')
    for i, lbl in enumerate(x_labels):
        p.append(f'<text x="{xs[i]:.1f}" y="{top + ph + 20}" text-anchor="middle" '
                 f'font-size="11" fill="#4b5563">{html.escape(str(lbl))}</text>')
    p.append(f'<line x1="{left}" y1="{top + ph}" x2="{left + pw}" '
             f'y2="{top + ph}" stroke="#9ca3af"/>')
    p.append(f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top + ph}" '
             f'stroke="#9ca3af"/>')
    p.append(f'<text x="16" y="{top + ph / 2}" text-anchor="middle" '
             f'font-size="12" fill="#374151" '
             f'transform="rotate(-90 16 {top + ph / 2})">{html.escape(y_label)}</text>')
    for _, vs, color in series:
        pts = " ".join(f"{xs[i]:.1f},{yp(v):.1f}" for i, v in enumerate(vs) if v == v)
        p.append(f'<polyline points="{pts}" fill="none" stroke="{color}" '
                 f'stroke-width="2"/>')
        p.extend(f'<circle cx="{xs[i]:.1f}" cy="{yp(v):.1f}" r="3" fill="{color}"/>'
                 for i, v in enumerate(vs) if v == v)
    if len(series) > 1:
        for i, (label, _, color) in enumerate(series):
            y = top + 12 + i * 16
            p.append(f'<line x1="{left + 10}" y1="{y}" x2="{left + 28}" y2="{y}" '
                     f'stroke="{color}" stroke-width="2"/>')
            p.append(f'<text x="{left + 34}" y="{y + 4}" font-size="11" '
                     f'fill="#374151">{html.escape(label)}</text>')
    p.append("</svg>")
    return "\n".join(p)


def _key_findings(results):
    maes = [r["metrics"]["mae"] for r in results]
    fracs = [r["fraction"] for r in results]
    pct = lambda i: int(round(fracs[i] * 100))
    best_i = int(np.argmin(maes))
    drops = [(maes[i - 1] - maes[i], i) for i in range(1, len(maes))]
    drop, elbow_i = max(drops, key=lambda t: t[0]) if drops else (0.0, 0)
    within = next((i for i, m in enumerate(maes) if m <= min(maes) * 1.05),
                  len(maes) - 1)
    gain = maes[0] - maes[-1]
    lines = [
        f"Best validation MAE: {min(maes):.3f} at {pct(best_i)}% of training "
        f"scenes ({results[best_i]['n_train_scenes']} scenes, "
        f"{results[best_i]['n_train_pairs']} pairs).",
        f"Largest single MAE drop: {drop:.3f} moving from "
        f"{pct(elbow_i - 1)}% to {pct(elbow_i)}% (elbow at {pct(elbow_i)}%).",
        f"First fraction within 5% of best MAE: {pct(within)}%.",
        (f"More data helps: MAE improves by {gain:.3f} from 20% to 100%."
         if gain > 0 else
         f"More data did not help: MAE changes by {gain:.3f} from 20% to 100%."),
    ]
    return "".join(f"<li>{html.escape(x)}</li>" for x in lines)


def build_report(results, args):
    headers = ["Fraction", "Train scenes", "Train pairs", "MAE", "RMSE",
               "Spearman", "Decision Acc"] + [f"MAE {lo}-{hi}" for lo, hi in WEAR_BANDS]
    rows = []
    for r in results:
        m = r["metrics"]
        cells = [f"{int(round(r['fraction'] * 100))}%", str(r["n_train_scenes"]),
                 str(r["n_train_pairs"]), f"{m['mae']:.3f}", f"{m['rmse']:.3f}",
                 f"{m['spearman']:.3f}", f"{m['decision_acc'] * 100:.1f}%"] + [
            f"{m['band_mae'][f'{lo}-{hi}']:.3f}" for lo, hi in WEAR_BANDS]
        rows.append("<tr>" + "".join(f"<td>{html.escape(c)}</td>"
                                     for c in cells) + "</tr>")
    table = ("<table><thead><tr>"
             + "".join(f"<th>{html.escape(h)}</th>" for h in headers)
             + "</tr></thead><tbody>" + "".join(rows) + "</tbody></table>")
    size_chart = _svg_chart(
        [("Val MAE", [r["metrics"]["mae"] for r in results], LINE_COLORS[0])],
        [f"{int(round(r['fraction'] * 100))}%" for r in results],
        "Validation MAE vs Training-Set Size", "MAE")
    epoch_chart = _svg_chart(
        [(f"{int(round(r['fraction'] * 100))}%", r["history"],
          LINE_COLORS[i % len(LINE_COLORS)]) for i, r in enumerate(results)],
        [str(e) for e in range(1, args.epochs + 1)],
        "Per-Epoch Validation MAE by Training Fraction", "Val MAE", width=720)
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"/>
<title>ConvNeXt Data Scaling Experiment</title>
<style>
 body {{ font-family: -apple-system, Segoe UI, Roboto, sans-serif; margin: 0;
        padding: 24px 32px; color: #111827; background: #f9fafb; }}
 h1 {{ font-size: 24px; margin: 0 0 4px; }}
 h2 {{ font-size: 17px; margin: 28px 0 10px; }}
 .meta {{ color: #6b7280; font-size: 13px; margin-bottom: 16px; }}
 .card {{ background: #fff; border: 1px solid #e5e7eb; border-radius: 8px;
         padding: 16px; margin-bottom: 18px; }}
 table {{ border-collapse: collapse; width: 100%; font-size: 13px; }}
 th, td {{ border: 1px solid #e5e7eb; padding: 6px 9px; text-align: right; }}
 th {{ background: #f3f4f6; font-weight: 600; }}
 td:first-child, th:first-child {{ text-align: left; }}
 ul {{ margin: 6px 0 0; padding-left: 20px; line-height: 1.6; }}
 .chart {{ max-width: 900px; }}
</style></head><body>
<h1>ConvNeXt Data Scaling Experiment</h1>
<div class="meta">Model: {html.escape(DEFAULT_MODEL_NAME)} | trained from
ImageNet weights per fraction | epochs={args.epochs} | batch={args.batch} |
lr={args.lr} | fixed seeded val split (rng {RNG_SEED})</div>
<h2>Summary</h2><div class="card">{table}</div>
<h2>Validation MAE vs Training-Set Size</h2>
<div class="card chart">{size_chart}</div>
<h2>Per-Epoch Validation MAE</h2><div class="card chart">{epoch_chart}</div>
<h2>Key Findings</h2><div class="card"><ul>{_key_findings(results)}</ul></div>
</body></html>
"""


def main(argv=None) -> int:
    args = _parse_args(argv)
    device = _resolve_device(args.device)
    print(f"[device] {describe_device(device)}")

    scenes = discover_pairs()
    if not scenes:
        print("error: no wear-ladder pairs found", file=sys.stderr)
        return 1
    train_pool, val_names = split_scenes(scenes)
    print(f"[split] {len(scenes)} scenes -> train pool={len(train_pool)}, "
          f"val={len(val_names)} (fixed)")

    results = []
    for fraction in SCENE_FRACTIONS:
        n_train = max(1, round(fraction * len(train_pool)))
        train_names = train_pool[:n_train]
        n_pairs = sum(len(scenes[n]) for n in train_names)
        print(f"Fraction {int(round(fraction * 100))}%: training on "
              f"{len(train_names)} scenes ({n_pairs} pairs), "
              f"val on {len(val_names)} scenes...")
        result = train_fraction(scenes, train_names, val_names, args, device)
        result["fraction"] = fraction
        results.append(result)
        m = result["metrics"]
        print(f"  MAE={m['mae']:.3f} RMSE={m['rmse']:.3f} "
              f"Spearman={m['spearman']:.3f} DecisionAcc={m['decision_acc']:.3f}")

    JSON_PATH.write_text(json.dumps(results, indent=2))
    HTML_PATH.write_text(build_report(results, args))
    print(f"results: {JSON_PATH}")
    print(f"report : {HTML_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
