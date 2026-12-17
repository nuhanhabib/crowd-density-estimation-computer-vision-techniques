"""Tiny synthetic datasets in the on-disk formats of Arbeitsplatz (COCO JSON)
and JHU-CROWD++ (images/ + gt/*.txt). Used by the tests and by
``scripts/check_data.py --dry-run`` so the pipeline can be checked without
downloading anything."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

# (width, height, number of heads) per image: small, odd-sized, empty,
# large and very dense cases.
DEFAULT_SPECS = [(640, 480, 25), (300, 200, 3), (1024, 768, 0),
                 (2600, 1500, 400), (800, 1203, 1)]


def _random_image(rng, w, h):
    arr = rng.integers(0, 255, size=(h, w, 3), dtype=np.uint8)
    return Image.fromarray(arr)


def _random_points(rng, w, h, n, edge_fraction=0.2):
    pts = np.stack([rng.uniform(0, w - 1, n), rng.uniform(0, h - 1, n)], 1)
    # Put some heads right at the border to exercise the clipping code.
    m = int(n * edge_fraction)
    if m:
        pts[:m // 2, 0] = rng.uniform(0, 3, m // 2)
        pts[m // 2:m, 1] = rng.uniform(h - 3, h - 1, m - m // 2)
    return pts.astype(np.float32)


def make_arbeitsplatz(root, specs=DEFAULT_SPECS, seed=0, splits=("train", "valid", "test")):
    rng = np.random.default_rng(seed)
    root = Path(root)
    truth = {}
    for split in splits:
        d = root / split
        d.mkdir(parents=True, exist_ok=True)
        images, anns = [], []
        for i, (w, h, n) in enumerate(specs):
            name = f"{split}_{i:03d}.jpg"
            _random_image(rng, w, h).save(d / name, quality=90)
            images.append({"id": i, "file_name": name, "width": w, "height": h})
            pts = _random_points(rng, w, h, n)
            for j, (cx, cy) in enumerate(pts):
                bw, bh = rng.uniform(4, 30), rng.uniform(4, 30)
                anns.append({"id": len(anns), "image_id": i, "category_id": 1,
                             "bbox": [float(cx - bw / 2), float(cy - bh / 2),
                                      float(bw), float(bh)],
                             "area": float(bw * bh), "iscrowd": 0})
            truth[(split, name)] = n
        with open(d / "_annotations.coco.json", "w") as f:
            json.dump({"images": images, "annotations": anns,
                       "categories": [{"id": 1, "name": "person"}]}, f)
    return truth


def make_jhu(root, specs=DEFAULT_SPECS, seed=1, splits=("train", "val", "test")):
    rng = np.random.default_rng(seed)
    root = Path(root)
    truth = {}
    for split in splits:
        (root / split / "images").mkdir(parents=True, exist_ok=True)
        (root / split / "gt").mkdir(parents=True, exist_ok=True)
        labels = []
        for i, (w, h, n) in enumerate(specs):
            stem = f"{i + 1:04d}"
            img = _random_image(rng, w, h)
            if i == 1:
                img = img.convert("L")  # JHU contains some grayscale images
            img.save(root / split / "images" / f"{stem}.jpg", quality=90)
            pts = _random_points(rng, w, h, n)
            with open(root / split / "gt" / f"{stem}.txt", "w") as f:
                for x, y in pts:
                    f.write(f"{x:.0f} {y:.0f} 10 10 1 0\n")
            labels.append(f"{stem},{n},stadium,0,{int(n == 0)}")
            truth[(split, f"{stem}.jpg")] = n
        (root / split / "image_labels.txt").write_text("\n".join(labels) + "\n")
    return truth
