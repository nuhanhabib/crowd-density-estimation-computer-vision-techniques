"""Overfit check (plan Step 5, first verification): train on a handful of
fixed crops until the model memorises them. If the loss and the count error
do not fall, something in the model, loss or optimiser is broken, and a long
run would be wasted.

    python scripts/overfit_check.py configs/arbeitsplatz/csrnetpp_final.yaml \
        --set data.root=data/arbeitsplatz
    # quick CPU version:
    python scripts/overfit_check.py <config> --images 4 --crop 256 --steps 150 \
        --set data.root=data/arbeitsplatz model.pretrained=false

Exits with status 1 if the count error on the training crops does not fall
below --target-ratio of its starting value.
"""

from __future__ import annotations

import argparse
import random
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from crowdcount.data import build_dataset  # noqa: E402
from crowdcount.engine import data_kwargs, pick_device  # noqa: E402
from crowdcount.losses import build_loss  # noqa: E402
from crowdcount.models import build_model, get_param_groups  # noqa: E402
from crowdcount.utils import load_config, set_seed  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config")
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--images", type=int, default=10)
    ap.add_argument("--crop", type=int, default=512)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--lr-mult", type=float, default=10.0,
                    help="multiply the config learning rates (faster memorising)")
    ap.add_argument("--target-ratio", type=float, default=0.3)
    args = ap.parse_args()

    cfg = load_config(args.config, args.set)
    set_seed(cfg.get("seed", 42))
    dev = pick_device(cfg.get("device", "auto"))
    name, root, kw = data_kwargs(cfg["data"])
    for k in ("batch_size", "num_workers", "val_split", "test_split", "cache_dir"):
        kw.pop(k, None)
    kw.update(crop_size=args.crop, num_crops=1, scale_range=None, color_jitter=False,
              flip_prob=0.0)
    ds = build_dataset(name, root, "train", **kw)
    # pick images that actually contain people, one fixed crop each
    random.seed(0)
    batch, i = [], 0
    while len(batch) < args.images and i < ds.num_images:
        item = ds[i]
        if item["count"] > 0:
            batch.append(item)
        i += 1
    images = torch.stack([b["image"] for b in batch]).to(dev)
    gt = torch.stack([b["density"] for b in batch]).to(dev)
    counts = gt.sum(dim=(1, 2, 3))
    print(f"{len(batch)} fixed {args.crop}px crops, heads per crop: "
          f"{[round(c) for c in counts.tolist()]}")

    mcfg = dict(cfg["model"])
    model = build_model(mcfg.pop("name"), **mcfg).to(dev).train()
    lcfg = dict(cfg["loss"])
    head_w = lcfg.pop("count_head_weight", 1.0)
    loss_fn = build_loss(lcfg.pop("name"), **lcfg)
    o = cfg.get("optim", {})
    opt = torch.optim.Adam(get_param_groups(model, o.get("backbone_lr", 1e-5) * args.lr_mult,
                                            o.get("new_layers_lr", 1e-4) * args.lr_mult, 0.0))

    def count_mae():
        model.eval()
        with torch.no_grad():
            out = model(images)
        model.train()
        return (out.sum(dim=(1, 2, 3)) - counts).abs().mean().item()

    start = count_mae()
    print(f"step    0  count MAE {start:8.2f}")
    t0 = time.time()
    for step in range(1, args.steps + 1):
        out = model(images)
        log_count = None
        if isinstance(out, tuple):
            out, log_count = out
        loss, _ = loss_fn(out, gt)
        if log_count is not None:
            loss = loss + head_w * (log_count - torch.log1p(counts)).abs().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), o.get("grad_clip", 1.0))
        opt.step()
        if step % max(1, args.steps // 10) == 0 or step == args.steps:
            print(f"step {step:4d}  loss {loss.item():10.4f}  count MAE {count_mae():8.2f}  "
                  f"({time.time() - t0:.0f}s)", flush=True)
    end = count_mae()
    ok = end < args.target_ratio * start
    print(f"\ncount MAE {start:.2f} -> {end:.2f} ({100 * end / max(start, 1e-9):.0f}% of start): "
          f"{'PASS' if ok else 'FAIL'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
