"""
dataset_csrnetpp.py — Roboflow loader with added scale variation augmentation.

Same as dataset_roboflow.py but with:
  + Random scale variation (0.8x to 1.2x) before random crop
  - Existing: horizontal flip, color jitter, 9 crops/image
"""

from __future__ import annotations

import os
import json
import random
from pathlib import Path
from typing import Optional, Tuple, List, Dict

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree
import torchvision.transforms as T
import torchvision.transforms.functional as TF


# ----------------------------------------------------------------------
# COCO JSON parsing
# ----------------------------------------------------------------------
def load_coco_points(json_path: str) -> Dict[int, np.ndarray]:
    with open(json_path) as f:
        data = json.load(f)
    id_to_points: Dict[int, List] = {img["id"]: [] for img in data["images"]}
    for ann in data["annotations"]:
        x, y, w, h = ann["bbox"]
        cx, cy = x + w / 2.0, y + h / 2.0
        if ann["image_id"] in id_to_points:
            id_to_points[ann["image_id"]].append([cx, cy])
    return {
        img_id: (np.array(pts, dtype=np.float32) if pts
                 else np.zeros((0, 2), dtype=np.float32))
        for img_id, pts in id_to_points.items()
    }


def load_coco_image_list(json_path: str) -> List[Dict]:
    with open(json_path) as f:
        data = json.load(f)
    return data["images"]


# ----------------------------------------------------------------------
# Density-map generation (adaptive Gaussian)
# ----------------------------------------------------------------------
def generate_density_map(
    points: np.ndarray, map_shape: Tuple[int, int],
    mode: str = "adaptive", fixed_sigma: float = 4.0,
    k_neighbours: int = 3, beta: float = 0.3,
    min_sigma: float = 1.0, max_sigma: float = 20.0,
) -> np.ndarray:
    H, W = map_shape
    density = np.zeros((H, W), dtype=np.float32)
    if len(points) == 0:
        return density

    xs = np.clip(np.round(points[:, 0]).astype(np.int32), 0, W - 1)
    ys = np.clip(np.round(points[:, 1]).astype(np.int32), 0, H - 1)

    if mode == "fixed":
        for x, y in zip(xs, ys):
            density[y, x] += 1.0
        return gaussian_filter(density, sigma=fixed_sigma, mode="constant")

    if len(points) == 1:
        sigmas = np.array([fixed_sigma], dtype=np.float32)
    else:
        tree = cKDTree(points)
        k = min(k_neighbours + 1, len(points))
        dists, _ = tree.query(points, k=k)
        mean_knn = dists[:, 1:].mean(axis=1) if k > 1 else np.full(len(points), fixed_sigma)
        sigmas = beta * mean_knn

    sigmas = np.clip(sigmas, min_sigma, max_sigma).astype(np.float32)
    for x, y, s in zip(xs, ys, sigmas):
        canvas = np.zeros((H, W), dtype=np.float32)
        canvas[y, x] = 1.0
        density += gaussian_filter(canvas, sigma=float(s), mode="constant")
    return density


# ----------------------------------------------------------------------
# Dataset
# ----------------------------------------------------------------------
class RoboflowCrowdDatasetPP(Dataset):
    """Roboflow dataset with scale variation augmentation."""

    def __init__(
        self, root: str, split: str = "train",
        crop_size: int = 512, downsample_ratio: int = 8,
        density_mode: str = "adaptive", num_crops: int = 9,
        scale_range: Tuple[float, float] = (0.8, 1.2),  # NEW
        max_image_side: int = 2048,
        is_train: Optional[bool] = None,
    ):
        super().__init__()
        self.root = Path(root)
        self.split = split
        self.crop_size = crop_size
        self.downsample_ratio = downsample_ratio
        self.density_mode = density_mode
        self.num_crops = num_crops
        self.scale_range = scale_range
        self.max_image_side = max_image_side
        self.is_train = (split == "train") if is_train is None else is_train

        split_dir = split if split != "val" else "valid"
        self.img_dir = self.root / split_dir
        json_path = self.img_dir / "_annotations.coco.json"
        if not json_path.exists():
            raise FileNotFoundError(f"Annotations not found: {json_path}")

        self._image_list = load_coco_image_list(str(json_path))
        self._points_by_id = load_coco_points(str(json_path))

        if self.is_train:
            self._image_list = self._image_list * self.num_crops

        self.normalize = T.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        )
        self.color_jitter = T.ColorJitter(
            brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1,
        )

    def __len__(self) -> int:
        return len(self._image_list)

    def _load_sample(self, idx: int):
        img_info = self._image_list[idx]
        img_path = self.img_dir / img_info["file_name"]
        img = Image.open(img_path).convert("RGB")
        points = self._points_by_id.get(img_info["id"],
                                         np.zeros((0, 2), dtype=np.float32))
        return img, points.copy()

    def _pad_to_multiple(self, img, points, multiple):
        w, h = img.size
        new_w = ((w + multiple - 1) // multiple) * multiple
        new_h = ((h + multiple - 1) // multiple) * multiple
        if (new_w, new_h) == (w, h):
            return img, points
        new_img = Image.new("RGB", (new_w, new_h), (0, 0, 0))
        new_img.paste(img, (0, 0))
        return new_img, points

    def __getitem__(self, idx: int):
        img, points = self._load_sample(idx)
        if self.is_train:
            img, density, gt_count = self._train_item(img, points)
        else:
            img, density, gt_count = self._eval_item(img, points)

        img_t = TF.to_tensor(img)
        img_t = self.normalize(img_t)
        density_t = torch.from_numpy(density).unsqueeze(0).float()
        gt_count_t = torch.tensor(gt_count, dtype=torch.float32)
        return {
            "image": img_t,
            "density": density_t,
            "count": gt_count_t,
        }

    def _train_item(self, img, points):
        # ---- (NEW) random scale variation 0.8x -- 1.2x -------------
        scale = random.uniform(self.scale_range[0], self.scale_range[1])
        w, h = img.size
        new_w, new_h = int(round(w * scale)), int(round(h * scale))
        img = img.resize((new_w, new_h), Image.BILINEAR)
        if len(points) > 0:
            points = points * scale
        w, h = new_w, new_h

        # ---- Pad if smaller than crop size -------------------------
        cs = self.crop_size
        if w < cs or h < cs:
            new_w, new_h = max(w, cs), max(h, cs)
            new_img = Image.new("RGB", (new_w, new_h), (0, 0, 0))
            new_img.paste(img, (0, 0))
            img = new_img
            w, h = new_w, new_h

        # ---- Random crop -------------------------------------------
        x0 = random.randint(0, w - cs)
        y0 = random.randint(0, h - cs)
        img = img.crop((x0, y0, x0 + cs, y0 + cs))

        if len(points) > 0:
            mask = ((points[:, 0] >= x0) & (points[:, 0] < x0 + cs) &
                    (points[:, 1] >= y0) & (points[:, 1] < y0 + cs))
            pts_crop = points[mask].copy()
            pts_crop[:, 0] -= x0
            pts_crop[:, 1] -= y0
        else:
            pts_crop = points.copy()

        # ---- Horizontal flip ---------------------------------------
        if random.random() < 0.5:
            img = img.transpose(Image.FLIP_LEFT_RIGHT)
            if len(pts_crop) > 0:
                pts_crop[:, 0] = cs - 1 - pts_crop[:, 0]

        # ---- Colour jitter -----------------------------------------
        img = self.color_jitter(img)

        # ---- Density map at stride 8 -------------------------------
        r = self.downsample_ratio
        dm_h, dm_w = cs // r, cs // r
        pts_ds = pts_crop / r if len(pts_crop) else pts_crop
        density = generate_density_map(pts_ds, (dm_h, dm_w), mode=self.density_mode)
        return img, density, float(len(pts_crop))

    def _eval_item(self, img, points):
        w, h = img.size
        if max(w, h) > self.max_image_side:
            scale = self.max_image_side / max(w, h)
            new_w, new_h = int(round(w * scale)), int(round(h * scale))
            img = img.resize((new_w, new_h), Image.BILINEAR)
            if len(points) > 0:
                points = points * scale

        img, points = self._pad_to_multiple(img, points, self.downsample_ratio)
        w, h = img.size
        r = self.downsample_ratio
        dm_h, dm_w = h // r, w // r
        pts_ds = points / r if len(points) else points
        density = generate_density_map(pts_ds, (dm_h, dm_w), mode=self.density_mode)
        return img, density, float(len(points))


def _collate_eval(batch):
    assert len(batch) == 1
    return batch[0]


def build_dataloader(
    root, split="train", batch_size=8, num_workers=4,
    crop_size=512, downsample_ratio=8, density_mode="adaptive",
    num_crops=9, scale_range=(0.8, 1.2),
):
    ds = RoboflowCrowdDatasetPP(
        root=root, split=split, crop_size=crop_size,
        downsample_ratio=downsample_ratio, density_mode=density_mode,
        num_crops=num_crops, scale_range=scale_range,
    )
    if ds.is_train:
        return DataLoader(ds, batch_size=batch_size, shuffle=True,
                          num_workers=num_workers, pin_memory=True, drop_last=True)
    return DataLoader(ds, batch_size=1, shuffle=False,
                      num_workers=num_workers, pin_memory=True,
                      collate_fn=_collate_eval)


if __name__ == "__main__":
    import sys
    root = sys.argv[1] if len(sys.argv) > 1 else "."
    print("=== CSRNet++ train loader ===")
    loader = build_dataloader(root, "train", batch_size=2, num_workers=0, num_crops=1)
    batch = next(iter(loader))
    print(f"image  : {batch['image'].shape}")
    print(f"density: {batch['density'].shape}")
    print(f"sum(D) : {batch['density'].sum(dim=(1,2,3)).tolist()}")
    print(f"count  : {batch['count'].tolist()}")
    print(f"items  : {len(loader.dataset)}")
