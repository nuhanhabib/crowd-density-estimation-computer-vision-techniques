"""Count people in images and save density heatmap overlays.

    python scripts/infer.py --checkpoint runs/<name>/best.pt --images photo.jpg folder/ \
        --out outputs/infer

Prints the count and the inference time per image and writes
<out>/<name>_heatmap.png plus counts.csv.
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import torch
import torchvision.transforms.functional as TF
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from crowdcount.data.base import IMAGENET_MEAN, IMAGENET_STD  # noqa: E402
from crowdcount.data.transforms import eval_prepare  # noqa: E402
from crowdcount.utils.viz import overlay  # noqa: E402
from eval import load_for_eval  # noqa: E402

import numpy as np  # noqa: E402

EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def collect(paths):
    for p in map(Path, paths):
        if p.is_dir():
            yield from sorted(q for q in p.iterdir() if q.suffix.lower() in EXTS)
        else:
            yield p


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--config", default=None)
    ap.add_argument("--images", nargs="+", required=True)
    ap.add_argument("--out", default="outputs/infer")
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    model, cfg, _, dev = load_for_eval(args.checkpoint, args.config, device=args.device)
    max_side = cfg["data"].get("max_image_side", 2048)
    stride = cfg["data"].get("downsample_ratio", 8)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for path in collect(args.images):
        img = Image.open(path).convert("RGB")
        w0, h0 = img.size
        img, _ = eval_prepare(img, np.zeros((0, 2), np.float32), max_side, stride)
        x = TF.normalize(TF.to_tensor(img), IMAGENET_MEAN, IMAGENET_STD)[None].to(dev)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            den = model(x)[0, 0]
        if dev.type == "cuda":
            torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000
        count = float(den.sum())
        overlay(np.asarray(img), den.clamp(min=0).cpu().numpy(), args.alpha).crop(
            (0, 0, min(img.size[0], w0), min(img.size[1], h0))).save(
            out / f"{path.stem}_heatmap.png")
        rows.append({"image": str(path), "count": round(count, 2), "time_ms": round(ms, 1),
                     "width": w0, "height": h0})
        print(f"{path.name}: {count:.1f} people  ({ms:.0f} ms)")
    with open(out / "counts.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"saved heatmaps and counts.csv to {out}")


if __name__ == "__main__":
    main()
