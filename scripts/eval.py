"""Evaluate a checkpoint with the full thesis metric suite.

    python scripts/eval.py --checkpoint runs/<name>/best.pt --split test
    python scripts/eval.py --config <yaml> --checkpoint legacy_best.pt --split test

Writes <out>/metrics_<split>.json and <out>/per_image_<split>.csv
(MAE, RMSE, MAPE, NAE, GAME(1-3), R^2, Pearson r, PSNR, SSIM, accuracy bands).
The config is read from the checkpoint unless --config is given (needed for
checkpoints of the original scripts).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from crowdcount.data import build_dataloader  # noqa: E402
from crowdcount.engine import data_kwargs, load_checkpoint, pick_device  # noqa: E402
from crowdcount.metrics import evaluate_model  # noqa: E402
from crowdcount.models import build_model  # noqa: E402
from crowdcount.utils import load_config  # noqa: E402

EVAL_KEYS = ("downsample_ratio", "density_mode", "max_image_side", "preserve_count",
             "cache_dir")


def load_for_eval(checkpoint, config=None, overrides=(), device="auto"):
    dev = pick_device(device)
    ckpt = load_checkpoint(checkpoint, dev)
    if config:
        cfg = load_config(config, overrides)
    else:
        cfg = ckpt["config"]
        if overrides:  # apply key=value overrides on the stored config
            import tempfile
            import yaml
            with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as f:
                yaml.safe_dump(cfg, f)
            cfg = load_config(f.name, overrides)
    mcfg = dict(cfg["model"])
    mcfg["pretrained"] = False
    model = build_model(mcfg.pop("name"), **mcfg).to(dev)
    model.load_state_dict(ckpt.get("model", ckpt))
    model.eval()
    return model, cfg, ckpt, dev


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--config", default=None)
    ap.add_argument("--split", default="test")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    ap.add_argument("--out", default=None, help="output folder (default: checkpoint folder)")
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    model, cfg, ckpt, dev = load_for_eval(args.checkpoint, args.config, args.set, args.device)
    name, root, kw = data_kwargs(cfg["data"])
    split = cfg["data"].get("test_split", "test") if args.split == "test" else args.split
    loader = build_dataloader(name, root, split, num_workers=args.num_workers,
                              pin_memory=dev.type == "cuda",
                              **{k: v for k, v in kw.items() if k in EVAL_KEYS})
    print(f"checkpoint: {args.checkpoint} (epoch {ckpt.get('epoch', '?')}, "
          f"best val MAE {ckpt.get('best_mae', float('nan')):.2f})")
    print(f"evaluating {cfg['model']['name']} on {name}/{split}: {len(loader.dataset)} images")
    t0 = time.time()
    metrics, rows = evaluate_model(model, loader, dev, full=True, log_every=50)
    metrics["seconds"] = round(time.time() - t0, 1)

    out = Path(args.out) if args.out else Path(args.checkpoint).parent
    out.mkdir(parents=True, exist_ok=True)
    with open(out / f"per_image_{split}.csv", "w", newline="") as f:
        cols = ["name"] + [k for k in rows[0] if k != "name"]
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
        f.flush()
        os.fsync(f.fileno())
    # run_all.sh takes this file as "finished": write it last and in one step
    tmp = out / f"metrics_{split}.json.tmp"
    with open(tmp, "w") as f:
        json.dump({"dataset": name, "split": split, "model": cfg["model"]["name"],
                   "checkpoint": str(args.checkpoint), "metrics": metrics}, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(out / f"metrics_{split}.json")

    print(f"\n{'=' * 60}\n  {cfg['model']['name']} on {name}/{split} "
          f"({metrics['n_images']} images)\n{'=' * 60}")
    for k, label in [("mae", "MAE"), ("rmse", "RMSE"), ("mape_percent", "MAPE %"),
                     ("nae", "NAE"), ("game_1", "GAME(1)"), ("game_2", "GAME(2)"),
                     ("game_3", "GAME(3)"), ("r_squared", "R^2"), ("pearson_r", "Pearson r"),
                     ("psnr", "PSNR"), ("ssim", "SSIM"), ("pct_under_10", "within 10 %"),
                     ("pct_under_25", "within 25 %"), ("pct_under_50", "within 50 %")]:
        print(f"  {label:12s}: {metrics[k]:.4f}")
    print(f"\nsaved {out / f'metrics_{split}.json'} and per_image_{split}.csv")


if __name__ == "__main__":
    main()
