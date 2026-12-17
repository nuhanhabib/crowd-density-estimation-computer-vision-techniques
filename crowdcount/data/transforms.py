"""Point-aware image transforms (PIL image + (N, 2) head points as x, y).

These reproduce the augmentation of the surviving dataset_csrnetpp.py step
by step, including the order of random draws, so that a fixed seed gives the
same crops as the original training code:

    random.uniform(scale)  ->  random.randint(x0)  ->  random.randint(y0)
    ->  random.random() (flip)  ->  ColorJitter (torch RNG)
"""

from __future__ import annotations

import random
from typing import Optional, Tuple

import numpy as np
from PIL import Image

Points = np.ndarray


def _empty_points() -> Points:
    return np.zeros((0, 2), dtype=np.float32)


def resize_by_scale(img: Image.Image, points: Points, scale: float):
    """Resize by ``scale`` (bilinear) and scale the points with it."""
    w, h = img.size
    new_w, new_h = int(round(w * scale)), int(round(h * scale))
    img = img.resize((new_w, new_h), Image.BILINEAR)
    if len(points) > 0:
        points = points * scale
    return img, points


def limit_longest_side(img: Image.Image, points: Points, max_side: Optional[int]):
    """Downscale so that max(w, h) <= max_side (no-op if already smaller)."""
    if not max_side:
        return img, points
    w, h = img.size
    if max(w, h) <= max_side:
        return img, points
    return resize_by_scale(img, points, max_side / max(w, h))


def pad_to_min_size(img: Image.Image, points: Points, min_size: int):
    """Pad right/bottom with black so both sides are at least ``min_size``."""
    w, h = img.size
    if w >= min_size and h >= min_size:
        return img, points
    new_img = Image.new("RGB", (max(w, min_size), max(h, min_size)), (0, 0, 0))
    new_img.paste(img, (0, 0))
    return new_img, points


def pad_to_multiple(img: Image.Image, points: Points, multiple: int):
    """Pad right/bottom with black so both sides are multiples of ``multiple``."""
    w, h = img.size
    new_w = ((w + multiple - 1) // multiple) * multiple
    new_h = ((h + multiple - 1) // multiple) * multiple
    if (new_w, new_h) == (w, h):
        return img, points
    new_img = Image.new("RGB", (new_w, new_h), (0, 0, 0))
    new_img.paste(img, (0, 0))
    return new_img, points


def crop(img: Image.Image, points: Points, x0: int, y0: int, size: int):
    """Square crop; keeps only points inside [x0, x0+size) x [y0, y0+size)."""
    img = img.crop((x0, y0, x0 + size, y0 + size))
    if len(points) == 0:
        return img, points.copy()
    mask = ((points[:, 0] >= x0) & (points[:, 0] < x0 + size) &
            (points[:, 1] >= y0) & (points[:, 1] < y0 + size))
    out = points[mask].copy()
    out[:, 0] -= x0
    out[:, 1] -= y0
    return img, out


def random_crop(img: Image.Image, points: Points, size: int,
                rng: Optional[random.Random] = None):
    rng = rng or random
    w, h = img.size
    x0 = rng.randint(0, w - size)
    y0 = rng.randint(0, h - size)
    return crop(img, points, x0, y0, size)


def hflip(img: Image.Image, points: Points):
    """Mirror horizontally. Same point convention as the thesis code: x -> W-1-x."""
    w = img.size[0]
    img = img.transpose(Image.FLIP_LEFT_RIGHT)
    if len(points) > 0:
        points = points.copy()
        points[:, 0] = w - 1 - points[:, 0]
    return img, points


def train_augment(
    img: Image.Image,
    points: Points,
    crop_size: int = 512,
    scale_range: Optional[Tuple[float, float]] = (0.8, 1.2),
    flip_prob: float = 0.5,
    color_jitter=None,
    max_image_side: Optional[int] = None,
    rng: Optional[random.Random] = None,
):
    """Full training augmentation used by CSRNet++.

    ``max_image_side`` is applied before the random scale (used for very
    large JHU-CROWD++ images; the Arbeitsplatz run did not use it).
    Pass ``scale_range=None`` to disable scale augmentation (baseline CSRNet).
    """
    rng = rng or random
    img, points = limit_longest_side(img, points, max_image_side)
    if scale_range is not None:
        scale = rng.uniform(scale_range[0], scale_range[1])
        img, points = resize_by_scale(img, points, scale)
    img, points = pad_to_min_size(img, points, crop_size)
    img, points = random_crop(img, points, crop_size, rng)
    if rng.random() < flip_prob:
        img, points = hflip(img, points)
    if color_jitter is not None:
        img = color_jitter(img)
    return img, points


def eval_prepare(img: Image.Image, points: Points,
                 max_image_side: Optional[int] = 2048, multiple: int = 8):
    """Whole-image evaluation: cap the longest side, pad to the stride."""
    img, points = limit_longest_side(img, points, max_image_side)
    img, points = pad_to_multiple(img, points, multiple)
    return img, points
