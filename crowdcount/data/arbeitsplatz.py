"""Arbeitsplatz crowd-counting dataset (Roboflow Universe, COCO JSON export).

Expected layout (Roboflow "COCO JSON" download, unzipped):

    <root>/train/_annotations.coco.json  + images
    <root>/valid/_annotations.coco.json  + images
    <root>/test/_annotations.coco.json   + images

Each person is annotated with a bounding box; the head point is the box
centre, as in the surviving dataset_csrnetpp.py.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from .base import PointCrowdDataset

ANNOTATION_FILE = "_annotations.coco.json"


def load_coco(json_path) -> Tuple[List[dict], Dict[int, np.ndarray]]:
    """Return (images, {image_id: (N, 2) box-centre points})."""
    with open(json_path) as f:
        data = json.load(f)
    pts: Dict[int, list] = {img["id"]: [] for img in data["images"]}
    for ann in data.get("annotations", []):
        if ann["image_id"] not in pts:
            continue
        x, y, w, h = ann["bbox"]
        pts[ann["image_id"]].append([x + w / 2.0, y + h / 2.0])
    points = {
        k: (np.asarray(v, dtype=np.float32) if v else np.zeros((0, 2), np.float32))
        for k, v in pts.items()
    }
    return data["images"], points


class ArbeitsplatzDataset(PointCrowdDataset):
    def _list_samples(self):
        split_dir = self.root / self.split
        json_path = split_dir / ANNOTATION_FILE
        if not json_path.exists():
            raise FileNotFoundError(f"Annotations not found: {json_path}")
        images, self._points = load_coco(json_path)
        return [{"name": im["file_name"], "path": split_dir / im["file_name"],
                 "id": im["id"]} for im in images]

    def load_points(self, i):
        return self._points[self.samples[i]["id"]]
