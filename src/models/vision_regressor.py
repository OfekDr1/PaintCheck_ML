"""PaintCheck vision scorer: 4-channel (RGB + road mask) timm CNN.

Inference-only. The network is any ``timm`` classification backbone created
with ``num_classes=1`` and ``in_chans=4``; the single logit is mapped to a
wear score in ``[0, 100]`` via ``100 * sigmoid(logit)`` (higher = more paint
remaining).

The backbone is switchable through the config key ``vision.model_name``
(default ``convnext_tiny.fb_in22k``; e.g. ``resnet34``). A model fine-tuned
on a different backbone can be loaded from its checkpoint without editing
code, because :meth:`PaintVisionModel.load` rebuilds the architecture named
inside the checkpoint.

Checkpoint format
-----------------
``checkpoints/vision.pt`` is a plain ``torch.save`` dict with these keys::

    model_name : str            # timm architecture id
    img_size   : int            # square model input size
    in_chans   : int            # 4 (RGB + road mask)
    norm_mean  : list[float]    # 3 RGB normalisation means
    norm_std   : list[float]    # 3 RGB normalisation stds
    state_dict : dict           # model weights
    best_val_mae, best_epoch, history   # training metadata (ignored here)

Usage
-----
::

    from src.models.vision_regressor import PaintVisionModel

    model = PaintVisionModel.load("checkpoints/vision.pt")
    scores = model.predict(chips_bgr, masks_uint8)   # (N,) float64 in [0, 100]

``load`` is a classmethod on :class:`PaintVisionModel`; a module-level
:func:`load` alias is provided for convenience. ``predict_tile.py`` calls
``PaintVisionModel.load(checkpoint).predict(chips, masks, device=...)``.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
import torch
import torch.nn as nn

__all__ = ["PaintVisionModel", "IN_CHANS", "load"]

#: Number of input channels: RGB + binary road mask.
IN_CHANS = 4

#: Default architecture and input size when no checkpoint is available.
DEFAULT_MODEL_NAME = "convnext_tiny.fb_in22k"
DEFAULT_IMG_SIZE = 224

# ImageNet stats; used only if timm cannot resolve per-model stats.
_FALLBACK_MEAN = (0.485, 0.456, 0.406)
_FALLBACK_STD = (0.229, 0.224, 0.225)

MISSING_CHECKPOINT_WARNING = (
    "no checkpoint at {path}; falling back to pretrained backbone with an "
    "UNTRAINED head — scores will be uninformative until a fine-tuned "
    "checkpoint is supplied"
)


def _resolve_device(device: Optional[Union[str, torch.device]] = None) -> torch.device:
    """Map ``auto``/``cuda``/``cpu``/``None`` to a concrete torch device."""
    if isinstance(device, torch.device):
        if device.type == "cuda" and not torch.cuda.is_available():
            print("[vision] CUDA requested but unavailable -> falling back to CPU")
            return torch.device("cpu")
        return device
    preference = "auto" if device is None else str(device).strip().lower()
    if preference in {"", "auto"}:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if preference == "cpu":
        return torch.device("cpu")
    if preference == "cuda":
        if torch.cuda.is_available():
            return torch.device("cuda")
        print("[vision] CUDA requested but unavailable -> falling back to CPU")
        return torch.device("cpu")
    if preference.startswith("cuda:"):
        return torch.device(preference)
    raise ValueError(f"unknown device {device!r}; use auto, cuda, cpu or torch.device")


def describe_device(device: torch.device) -> str:
    """Human-readable device label, e.g. ``cuda:0 (NVIDIA GeForce RTX 3070)``."""
    if device.type == "cuda":
        index = device.index if device.index is not None else torch.cuda.current_device()
        return f"cuda:{index} ({torch.cuda.get_device_name(index)})"
    return "cpu"


class PaintVisionModel(nn.Module):
    """timm backbone with a 4-channel input and a single-logit score head."""

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL_NAME,
        img_size: int = DEFAULT_IMG_SIZE,
        pretrained: bool = True,
    ) -> None:
        super().__init__()
        import timm

        self.model_name = str(model_name)
        self.img_size = int(img_size)
        self.in_chans = IN_CHANS
        self.net = timm.create_model(
            self.model_name,
            pretrained=bool(pretrained),
            num_classes=1,
            in_chans=int(self.in_chans),
        )

        # Per-architecture ImageNet statistics from timm; stored so inference
        # preprocessing matches training exactly.
        try:
            data_cfg = timm.data.resolve_model_data_config(self.net)
            self.norm_mean: Tuple[float, float, float] = tuple(
                float(v) for v in data_cfg["mean"]
            )
            self.norm_std: Tuple[float, float, float] = tuple(
                float(v) for v in data_cfg["std"]
            )
        except Exception as exc:  # pragma: no cover - timm normally provides this
            print(f"[vision] could not resolve timm data config ({exc}); using ImageNet stats")
            self.norm_mean = _FALLBACK_MEAN
            self.norm_std = _FALLBACK_STD

        # Provenance / diagnostics (filled in by `load`).
        self.checkpoint_path: Optional[Path] = None
        self.fallback_used: bool = False
        self.best_val_mae: Optional[float] = None
        self.best_epoch: Optional[int] = None

    # ------------------------------------------------------------------ #
    # preprocessing
    # ------------------------------------------------------------------ #
    def preprocess(self, chip_bgr: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """Convert one BGR chip + road mask to a ``(4, S, S)`` float32 array.

        Exact inference-time equivalent of the training dataset:

        * BGR -> RGB;
        * image resized to ``(S, S)`` with ``INTER_AREA``;
        * mask resized with ``INTER_NEAREST`` and binarised to ``{0, 1}``;
        * RGB scaled to ``[0, 1]`` then normalised with the stored mean/std;
        * mask channel appended un-normalised.

        Parameters
        ----------
        chip_bgr:
            HxWx3 uint8 image as returned by ``cv2.imread``.
        mask:
            HxW uint8 ``{0, 255}`` or bool road mask aligned with the chip.
        """
        chip_bgr = np.asarray(chip_bgr)
        if chip_bgr.ndim != 3 or chip_bgr.shape[2] != 3:
            raise ValueError(
                f"chip must be an HxWx3 BGR array, got shape {chip_bgr.shape}"
            )
        mask = np.asarray(mask)
        if mask.ndim != 2:
            raise ValueError(f"mask must be a 2-D array, got shape {mask.shape}")
        if mask.shape[:2] != chip_bgr.shape[:2]:
            raise ValueError(
                f"chip {chip_bgr.shape[:2]} and mask {mask.shape[:2]} differ in size"
            )

        rgb = cv2.cvtColor(chip_bgr, cv2.COLOR_BGR2RGB)
        rgb = cv2.resize(rgb, (self.img_size, self.img_size), interpolation=cv2.INTER_AREA)
        image = rgb.astype(np.float32)

        if mask.dtype == bool:
            mask_u8 = mask.astype(np.uint8) * 255
        else:
            mask_u8 = mask.astype(np.uint8)
        mask_u8 = cv2.resize(
            mask_u8, (self.img_size, self.img_size), interpolation=cv2.INTER_NEAREST
        )
        mask_channel = (mask_u8 > 127).astype(np.float32)

        image = np.clip(image, 0.0, 255.0) / 255.0
        mean = np.asarray(self.norm_mean, dtype=np.float32)
        std = np.asarray(self.norm_std, dtype=np.float32)
        image = (image - mean) / std

        chw = np.concatenate(
            [np.ascontiguousarray(image.transpose(2, 0, 1)), mask_channel[None, :, :]],
            axis=0,
        ).astype(np.float32)
        return chw

    # ------------------------------------------------------------------ #
    # forward / inference
    # ------------------------------------------------------------------ #
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return shape ``(N, 1)`` logits."""
        return self.net(x)

    def load_state_dict(self, state_dict, strict: bool = True, assign: bool = False):
        """Load a checkpoint ``state_dict`` written in bare timm-key form.

        ``checkpoints/vision.pt`` stores the backbone weights without a module
        prefix (the old trainer saved the inner network's ``state_dict()``).
        This model keeps the backbone as the ``net`` submodule, so bare keys are
        prefixed transparently; already-prefixed dicts pass through unchanged.
        """
        if state_dict and not any(str(key).startswith("net.") for key in state_dict):
            state_dict = {f"net.{key}": value for key, value in state_dict.items()}
        return super().load_state_dict(state_dict, strict=strict, assign=assign)

    def predict(
        self,
        chips: Sequence[np.ndarray],
        masks: Sequence[np.ndarray],
        batch_size: int = 32,
        device: Optional[Union[str, torch.device]] = None,
    ) -> np.ndarray:
        """Score in-memory chips; returns ``(N,)`` float64 in ``[0, 100]``.

        Parameters
        ----------
        chips:
            BGR uint8 arrays as returned by ``cv2.imread``.
        masks:
            uint8 ``{0, 255}`` or bool arrays of the same HxW as each chip.
        batch_size:
            Chips per forward pass.
        device:
            ``None``/``auto`` -> CUDA when available, else CPU; ``cpu`` forces
            CPU; ``cuda`` (or ``cuda:N``) requests the GPU.
        """
        chips = list(chips)
        masks = list(masks)
        if len(chips) != len(masks):
            raise ValueError(
                f"got {len(chips)} chips but {len(masks)} masks; they must match 1:1"
            )
        if not chips:
            return np.empty(0, dtype=np.float64)

        target = _resolve_device(device)
        try:
            current = next(self.parameters()).device
        except StopIteration:  # pragma: no cover - a timm model always has params
            current = torch.device("cpu")
        if current != target:
            self.to(target)
        self.eval()

        batch_size = max(1, int(batch_size))
        scores: List[np.ndarray] = []
        with torch.no_grad():
            for start in range(0, len(chips), batch_size):
                batch_chips = chips[start : start + batch_size]
                batch_masks = masks[start : start + batch_size]
                batch = np.stack(
                    [
                        self.preprocess(chip, mask)
                        for chip, mask in zip(batch_chips, batch_masks)
                    ],
                    axis=0,
                )
                tensor = torch.from_numpy(batch).to(target, non_blocking=True)
                logits = self.forward(tensor).reshape(-1)
                batch_scores = torch.sigmoid(logits.float()) * 100.0
                scores.append(batch_scores.detach().cpu().numpy().astype(np.float64))
        return np.clip(np.concatenate(scores), 0.0, 100.0)

    # ------------------------------------------------------------------ #
    # checkpoint loading
    # ------------------------------------------------------------------ #
    @classmethod
    def load(
        cls,
        checkpoint_path: Union[str, Path],
        model_name_default: str = DEFAULT_MODEL_NAME,
        img_size_default: int = DEFAULT_IMG_SIZE,
        device: Optional[Union[str, torch.device]] = None,
    ) -> "PaintVisionModel":
        """Build a model from ``checkpoint_path`` (see module docstring).

        If the file is missing, prints a loud warning to stderr and returns a
        pretrained-backbone model with an untrained 4-channel head. The
        returned instance exposes ``fallback_used`` and ``checkpoint_path``.
        """
        path = Path(checkpoint_path).expanduser()
        target = _resolve_device(device)

        if path.is_file():
            payload = torch.load(path, map_location="cpu", weights_only=False)
            if not isinstance(payload, dict) or "state_dict" not in payload:
                raise ValueError(
                    f"checkpoint at {path} is not a PaintCheck state dict payload"
                )
            model = cls(
                model_name=str(payload.get("model_name") or model_name_default),
                img_size=int(payload.get("img_size") or img_size_default),
                pretrained=False,
            )
            if payload.get("norm_mean") is not None:
                model.norm_mean = tuple(float(v) for v in payload["norm_mean"])
            if payload.get("norm_std") is not None:
                model.norm_std = tuple(float(v) for v in payload["norm_std"])
            model.load_state_dict(payload["state_dict"])
            model.best_val_mae = (
                None
                if payload.get("best_val_mae") is None
                else float(payload["best_val_mae"])
            )
            model.best_epoch = (
                None if payload.get("best_epoch") is None else int(payload["best_epoch"])
            )
            model.checkpoint_path = path
            model.fallback_used = False
        else:
            print(
                MISSING_CHECKPOINT_WARNING.format(path=path),
                file=sys.stderr,
            )
            model = cls(
                model_name=model_name_default,
                img_size=img_size_default,
                pretrained=True,
            )
            model.checkpoint_path = path
            model.fallback_used = True

        model.to(target)
        model.eval()
        return model


def load(
    checkpoint_path: Union[str, Path],
    model_name_default: str = DEFAULT_MODEL_NAME,
    img_size_default: int = DEFAULT_IMG_SIZE,
    device: Optional[Union[str, torch.device]] = None,
) -> PaintVisionModel:
    """Module-level alias for :meth:`PaintVisionModel.load`."""
    return PaintVisionModel.load(
        checkpoint_path,
        model_name_default=model_name_default,
        img_size_default=img_size_default,
        device=device,
    )
