"""Density heatmap overlays (thesis Fig 5.11 style: jet colormap, alpha 0.5
[ASSUMPTION A-23])."""

from __future__ import annotations

import numpy as np
import torch
from PIL import Image

from ..data.base import IMAGENET_MEAN, IMAGENET_STD


def jet(x: np.ndarray) -> np.ndarray:
    """Jet colormap for values in [0, 1] -> uint8 RGB (no matplotlib needed)."""
    r = np.clip(1.5 - np.abs(4 * x - 3), 0, 1)
    g = np.clip(1.5 - np.abs(4 * x - 2), 0, 1)
    b = np.clip(1.5 - np.abs(4 * x - 1), 0, 1)
    return (np.stack([r, g, b], -1) * 255).astype(np.uint8)


def denormalize(image: torch.Tensor) -> np.ndarray:
    """(3, H, W) ImageNet-normalised tensor -> (H, W, 3) uint8."""
    img = image.detach().cpu().clone()
    for c in range(3):
        img[c] = img[c] * IMAGENET_STD[c] + IMAGENET_MEAN[c]
    return (img.clamp(0, 1).permute(1, 2, 0).numpy() * 255).astype(np.uint8)


def overlay(image_rgb: np.ndarray, density: np.ndarray, alpha: float = 0.5) -> Image.Image:
    d = np.asarray(density, dtype=np.float32)
    d = d / d.max() if d.max() > 0 else d
    heat = Image.fromarray(jet(d)).resize((image_rgb.shape[1], image_rgb.shape[0]),
                                          Image.BILINEAR)
    return Image.blend(Image.fromarray(image_rgb), heat, alpha)
