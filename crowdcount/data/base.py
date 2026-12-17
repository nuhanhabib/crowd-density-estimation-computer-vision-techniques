"""Shared dataset logic for point-annotated crowd counting datasets.

A subclass only has to list its samples and load (image, points) for one
sample. Train items are random 512x512 crops with scale / flip / colour
augmentation; eval items are whole images, longest side capped and padded
to a multiple of the stride. Every item is a dict:

    image    float tensor (3, H, W), ImageNet-normalised
    density  float tensor (1, H/8, W/8)
    count    float tensor (), number of annotated heads in the item
    name     image file name (str)
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import torch
import torchvision.transforms as T
import torchvision.transforms.functional as TF
from PIL import Image
from torch.utils.data import Dataset

from . import transforms as PT
from .density import generate_density_map

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class PointCrowdDataset(Dataset):
    def __init__(
        self,
        root: str,
        split: str = "train",
        crop_size: int = 512,
        downsample_ratio: int = 8,
        density_mode: str = "adaptive",
        num_crops: int = 9,
        scale_range: Optional[Tuple[float, float]] = (0.8, 1.2),
        flip_prob: float = 0.5,
        color_jitter: bool = True,
        max_image_side: Optional[int] = 2048,
        train_max_image_side: Optional[int] = None,
        preserve_count: bool = False,
        is_train: Optional[bool] = None,
        cache_dir: Optional[str] = None,
    ):
        super().__init__()
        if split == "val":
            split = "valid"
        self.root = Path(root)
        self.split = split
        self.crop_size = crop_size
        self.downsample_ratio = downsample_ratio
        self.density_mode = density_mode
        self.num_crops = num_crops
        self.scale_range = tuple(scale_range) if scale_range else None
        self.flip_prob = flip_prob
        self.max_image_side = max_image_side
        self.train_max_image_side = train_max_image_side
        self.preserve_count = preserve_count
        self.is_train = (split == "train") if is_train is None else is_train
        self.cache_dir = Path(cache_dir) if cache_dir else None

        self.samples: List[dict] = self._list_samples()
        # Each training image is visited num_crops times per epoch.
        self._index = list(range(len(self.samples)))
        if self.is_train:
            self._index = self._index * self.num_crops

        self.normalize = T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
        self.color_jitter = (T.ColorJitter(brightness=0.2, contrast=0.2,
                                           saturation=0.2, hue=0.1)
                             if color_jitter else None)

    # ------------------------------------------------------------------
    # To implement in subclasses
    # ------------------------------------------------------------------
    def _list_samples(self) -> List[dict]:
        """Return one dict per image, at least {'name': str, 'path': Path}."""
        raise NotImplementedError

    def load_points(self, i: int) -> np.ndarray:
        """Head points (N, 2) as (x, y) in original image pixels."""
        raise NotImplementedError

    # ------------------------------------------------------------------
    def __len__(self) -> int:
        return len(self._index)

    @property
    def num_images(self) -> int:
        return len(self.samples)

    def load_image(self, i: int) -> Image.Image:
        return Image.open(self.samples[i]["path"]).convert("RGB")

    def _density(self, points: np.ndarray, map_hw):
        r = self.downsample_ratio
        pts = points / r if len(points) else points
        return generate_density_map(pts, map_hw, mode=self.density_mode,
                                    preserve_count=self.preserve_count)

    def _train_item(self, img, points):
        img, points = PT.train_augment(
            img, points, crop_size=self.crop_size,
            scale_range=self.scale_range, flip_prob=self.flip_prob,
            color_jitter=self.color_jitter,
            max_image_side=self.train_max_image_side)
        cs, r = self.crop_size, self.downsample_ratio
        density = self._density(points, (cs // r, cs // r))
        return img, density, float(len(points))

    def _eval_cache_path(self, i: int) -> Optional[Path]:
        if self.cache_dir is None:
            return None
        tag = (f"{self.density_mode}_r{self.downsample_ratio}"
               f"_max{self.max_image_side}_pc{int(self.preserve_count)}")
        stem = Path(self.samples[i]["name"]).stem
        return self.cache_dir / self.split / tag / f"{stem}.npy"

    def _eval_item(self, i, img, points):
        img, points = PT.eval_prepare(img, points, self.max_image_side,
                                      self.downsample_ratio)
        w, h = img.size
        r = self.downsample_ratio
        cache = self._eval_cache_path(i)
        density = None
        if cache is not None and cache.exists():
            density = np.load(cache)
            if density.shape != (h // r, w // r):
                density = None
        if density is None:
            density = self._density(points, (h // r, w // r))
            if cache is not None:
                cache.parent.mkdir(parents=True, exist_ok=True)
                np.save(cache, density)
        return img, density, float(len(points))

    def __getitem__(self, idx: int):
        i = self._index[idx]
        img = self.load_image(i)
        points = self.load_points(i).astype(np.float32).copy()
        if self.is_train:
            img, density, count = self._train_item(img, points)
        else:
            img, density, count = self._eval_item(i, img, points)
        return {
            "image": self.normalize(TF.to_tensor(img)),
            "density": torch.from_numpy(density).unsqueeze(0).float(),
            "count": torch.tensor(count, dtype=torch.float32),
            "name": self.samples[i]["name"],
        }
