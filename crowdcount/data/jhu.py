"""JHU-CROWD++ dataset (Sindagi et al., 2020).

Expected layout (official release, unzipped):

    <root>/train/images/0001.jpg ...
    <root>/train/gt/0001.txt          one head per line: x y w h o b
    <root>/train/image_labels.txt     name,count,scene,weather,distractor (optional)
    <root>/val/...    <root>/test/...

Only the head centre (x, y) is used. Occlusion / blur flags and the
weather / distractor labels are ignored [ASSUMPTION A-17]. Images with no
heads (distractors) have an empty gt file and give an all-zero density map.
An image whose gt file is missing is skipped with a warning (a missing file
is not the same as zero heads); the skipped names are kept in
``dataset.missing_gt``.

Very large images are capped to a longest side of 2048 px for both training
and evaluation [ASSUMPTION A-14]. Evaluation density maps can be cached on
disk with ``cache_dir`` [ASSUMPTION A-13]; training maps depend on the random
crop and are built on the fly.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np

from .base import PointCrowdDataset

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def read_jhu_points(gt_path) -> np.ndarray:
    gt_path = Path(gt_path)
    if not gt_path.exists() or gt_path.stat().st_size == 0:
        return np.zeros((0, 2), dtype=np.float32)
    rows = []
    with open(gt_path) as f:
        for line in f:
            parts = line.replace(",", " ").split()
            if len(parts) >= 2:
                rows.append((float(parts[0]), float(parts[1])))
    if not rows:
        return np.zeros((0, 2), dtype=np.float32)
    return np.asarray(rows, dtype=np.float32)


class JHUCrowdDataset(PointCrowdDataset):
    def __init__(self, root, split="train", train_max_image_side=2048, **kwargs):
        super().__init__(root, split, train_max_image_side=train_max_image_side,
                         **kwargs)

    def _list_samples(self):
        # The official release names the validation folder "val".
        split_name = "val" if self.split == "valid" else self.split
        split_dir = self.root / split_name
        img_dir, gt_dir = split_dir / "images", split_dir / "gt"
        if not img_dir.is_dir():
            raise FileNotFoundError(f"Image folder not found: {img_dir}")
        samples, self.missing_gt = [], []
        for p in sorted(img_dir.iterdir()):
            if p.suffix.lower() not in IMAGE_EXTS:
                continue
            gt = gt_dir / f"{p.stem}.txt"
            if not gt.exists():
                self.missing_gt.append(p.name)
                continue
            samples.append({"name": p.name, "path": p, "gt": gt})
        if self.missing_gt:
            warnings.warn(f"{split_dir}: skipped {len(self.missing_gt)} image(s) "
                          f"without a gt file, e.g. {self.missing_gt[0]}")
        if not samples:
            raise FileNotFoundError(f"No annotated images in {img_dir}")
        self._points_cache = {}
        return samples

    def load_points(self, i):
        if i not in self._points_cache:
            self._points_cache[i] = read_jhu_points(self.samples[i]["gt"])
        return self._points_cache[i]
