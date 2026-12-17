"""Check the data pipeline.

Synthetic check (no download needed):
    python scripts/check_data.py --dry-run

Real dataset report:
    python scripts/check_data.py --dataset arbeitsplatz --root data/arbeitsplatz
    python scripts/check_data.py --dataset jhu --root data/jhu_crowd_v2.0 --cache-dir cache/jhu

For every split it reports the number of images, head-count statistics,
item shapes, density-map mass against the head count and loading time,
and fails if any check does not hold. ``--preview N`` writes N image /
density overlays per split to ``--out``.
"""

from __future__ import annotations

import argparse
import random
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from crowdcount.data import build_dataloader, build_dataset  # noqa: E402
from crowdcount.data.base import IMAGENET_MEAN, IMAGENET_STD  # noqa: E402
from crowdcount.data.synthetic import make_arbeitsplatz, make_jhu  # noqa: E402

SPLITS = {"arbeitsplatz": ("train", "valid", "test"), "jhu": ("train", "val", "test")}
# Split sizes reported in the thesis (Sec 4.3).
EXPECTED = {"arbeitsplatz": (1299, 113, 214), "jhu": (2272, 500, 1600)}


def _jet(x: np.ndarray) -> np.ndarray:
    """Small jet colormap (values in [0, 1]) without matplotlib."""
    r = np.clip(1.5 - np.abs(4 * x - 3), 0, 1)
    g = np.clip(1.5 - np.abs(4 * x - 2), 0, 1)
    b = np.clip(1.5 - np.abs(4 * x - 1), 0, 1)
    return (np.stack([r, g, b], -1) * 255).astype(np.uint8)


def save_preview(item, path: Path):
    img = item["image"].clone()
    for c in range(3):
        img[c] = img[c] * IMAGENET_STD[c] + IMAGENET_MEAN[c]
    img = (img.clamp(0, 1).permute(1, 2, 0).numpy() * 255).astype(np.uint8)
    d = item["density"][0].numpy()
    d = d / d.max() if d.max() > 0 else d
    heat = Image.fromarray(_jet(d)).resize((img.shape[1], img.shape[0]), Image.BILINEAR)
    out = Image.blend(Image.fromarray(img), heat, 0.5)
    path.parent.mkdir(parents=True, exist_ok=True)
    out.save(path)


def check_split(name, root, split, args, out_dir):
    is_train = split == "train"
    ds = build_dataset(name, root, split, num_crops=1, cache_dir=args.cache_dir,
                       preserve_count=args.preserve_count)
    n = ds.num_images if args.limit is None else min(args.limit, ds.num_images)
    counts, mass, gaps, t_load = [], [], [], []
    problems = []
    for i in range(n):
        t = time.time()
        item = ds[i]
        t_load.append(time.time() - t)
        img, den = item["image"], item["density"]
        c, s = item["count"].item(), den.sum().item()
        counts.append(c)
        mass.append(s)
        gaps.append(c - s)
        _, H, W = img.shape
        r = ds.downsample_ratio
        if den.shape != (1, H // r, W // r):
            problems.append(f"{item['name']}: density {tuple(den.shape)} vs image {tuple(img.shape)}")
        if is_train and (H, W) != (ds.crop_size, ds.crop_size):
            problems.append(f"{item['name']}: train crop is {H}x{W}")
        if not is_train and (H % r or W % r):
            problems.append(f"{item['name']}: eval size {H}x{W} not a multiple of {r}")
        if den.min().item() < 0 or not torch.isfinite(den).all() or not torch.isfinite(img).all():
            problems.append(f"{item['name']}: negative or non-finite values")
        if s > c + 1e-2:
            problems.append(f"{item['name']}: density mass {s:.3f} > count {c:.0f}")
        if args.preserve_count and abs(s - c) > 1e-2 * max(1.0, c):
            problems.append(f"{item['name']}: density mass {s:.3f} != count {c:.0f}")
        if i < args.preview:
            save_preview(item, out_dir / name / split / f"{Path(item['name']).stem}.png")

    counts, mass, gaps = map(np.asarray, (counts, mass, gaps))
    what = "random 512 crops" if is_train else "full images"
    print(f"\n[{name}/{split}] {ds.num_images} images, checked {n} ({what})")
    missing = getattr(ds, "missing_gt", [])
    if missing:
        print(f"  WARNING        : {len(missing)} image(s) skipped, no gt file "
              f"(e.g. {', '.join(missing[:3])})")
    if n:
        print(f"  heads per item : mean {counts.mean():.1f}, median {np.median(counts):.0f}, "
              f"min {counts.min():.0f}, max {counts.max():.0f}, total {counts.sum():.0f}")
        print(f"  density mass   : total {mass.sum():.1f} vs heads {counts.sum():.0f} "
              f"(border loss {100 * gaps.sum() / max(counts.sum(), 1):.2f}%, "
              f"max per item {gaps.max():.2f})")
        print(f"  load time      : mean {1000 * np.mean(t_load):.0f} ms, "
              f"max {1000 * np.max(t_load):.0f} ms per item")
    for p in problems[:20]:
        print("  PROBLEM:", p)
    return ds.num_images, problems


def check_loader(name, root, split_train):
    tl = build_dataloader(name, root, split_train, batch_size=4, num_workers=0,
                          num_crops=1, pin_memory=False)
    b = next(iter(tl))
    print(f"\n[{name}] train batch: image {tuple(b['image'].shape)}, "
          f"density {tuple(b['density'].shape)}, count {b['count'].tolist()}")
    ok = b["image"].shape[1:] == (3, 512, 512) and b["density"].shape[1:] == (1, 64, 64)
    return [] if ok else ["train batch has the wrong shape"]


def run(name, root, args, out_dir, expected=None):
    problems, sizes = [], []
    splits = args.splits or SPLITS[name]
    for split in splits:
        n, p = check_split(name, root, split, args, out_dir)
        sizes.append(n)
        problems += p
    if "train" in splits:
        problems += check_loader(name, root, "train")
    if expected and args.limit is None and args.splits is None:
        if tuple(sizes) != expected:
            print(f"\n[{name}] NOTE split sizes {tuple(sizes)} differ from the thesis {expected}")
    return problems


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true", help="check on synthetic data")
    ap.add_argument("--dataset", choices=list(SPLITS))
    ap.add_argument("--root")
    ap.add_argument("--splits", nargs="+", default=None,
                    help="only check these splits (e.g. --splits train)")
    ap.add_argument("--limit", type=int, default=None, help="images per split")
    ap.add_argument("--preview", type=int, default=0, help="overlays to save per split")
    ap.add_argument("--out", default="outputs/data_check")
    ap.add_argument("--cache-dir", default=None, help="cache eval density maps here")
    ap.add_argument("--preserve-count", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    out_dir = Path(args.out)

    problems = []
    if args.dry_run:
        with tempfile.TemporaryDirectory() as tmp:
            make_arbeitsplatz(Path(tmp) / "arbeitsplatz")
            make_jhu(Path(tmp) / "jhu")
            for name in SPLITS:
                problems += run(name, Path(tmp) / name, args, out_dir)
    else:
        if not args.dataset or not args.root:
            ap.error("--dataset and --root are required unless --dry-run is given")
        problems += run(args.dataset, args.root, args, out_dir, EXPECTED[args.dataset])

    print("\nRESULT:", "OK" if not problems else f"{len(problems)} problem(s)")
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
