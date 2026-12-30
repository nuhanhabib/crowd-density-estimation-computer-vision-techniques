"""Density maps of the sample photos for the thesis results chapter.

    python scripts/thesis_density_maps.py --runs runs --out results/thesis

Uses the four unseen Arbeitsplatz test photos chosen by thesis_figures.py
(results/thesis/stats.json, "sample_photos") and the best checkpoints of the
CSRNet baseline and the revised CSRNet++. Each photo is prepared exactly as in
testing, so the counts match results/runs/*/per_image_test.csv. Nothing is
trained and no checkpoint is changed.

Writes density_maps.pdf and .png (photo, ground truth, CSRNet, CSRNet++ for
each photo), density_maps.json (counts) and density_maps.npz (the maps).
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

from crowdcount.data import build_dataset  # noqa: E402
from crowdcount.engine import data_kwargs  # noqa: E402
from crowdcount.utils.viz import denormalize  # noqa: E402
from eval import EVAL_KEYS, load_for_eval  # noqa: E402

MODELS = {"CSRNet": "arbeitsplatz_csrnet_baseline",
          "CSRNet++": "arbeitsplatz_csrnetpp_improved"}
INK = "#191919"


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default="runs", help="folder with the trained runs")
    ap.add_argument("--out", default="results/thesis")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    out = Path(args.out)
    stats = json.loads((REPO / "results/thesis/stats.json").read_text())
    names = [s["image"] for s in stats["sample_photos"]]

    preds, gts, photos, counts = {m: [] for m in MODELS}, [], [], []
    dataset = None
    for m, run in MODELS.items():
        model, cfg, ckpt, dev = load_for_eval(Path(args.runs) / run / "best.pt", device=args.device)
        if dataset is None:
            name, root, kw = data_kwargs(cfg["data"])
            dataset = build_dataset(name, root, "test",
                                    **{k: v for k, v in kw.items() if k in EVAL_KEYS})
            lookup = {dataset.samples[dataset._index[i]]["name"]: i for i in range(len(dataset))}
            for n in names:
                item = dataset[lookup[n]]
                gts.append(item["density"][0].numpy())
                photos.append(denormalize(item["image"]))
                counts.append({"image": n, "true": float(item["count"])})
        with open(REPO / "results/runs" / run / "per_image_test.csv", newline="") as f:
            saved = {r["name"]: float(r["pred_count"]) for r in csv.DictReader(f)}
        for k, n in enumerate(names):
            x = dataset[lookup[n]]["image"][None].to(dev)
            with torch.no_grad():
                den = model(x)[0, 0].float().cpu().numpy()
            c = float(den.sum())
            assert abs(c - saved[n]) < 0.05, (run, n, c, saved[n])
            preds[m].append(den)
            counts[k][m] = round(c, 2)
        del model
        torch.cuda.empty_cache()

    plt.rcParams.update({"font.size": 9, "font.family": "DejaVu Sans", "pdf.fonttype": 42,
                         "text.color": INK})
    cols = ["Photo", "Ground truth"] + list(MODELS)
    fig, ax = plt.subplots(len(names), 4, figsize=(7, 1.55 * len(names) + 0.3))
    for r, n in enumerate(names):
        vmax = max(gts[r].max(), *(preds[m][r].max() for m in MODELS))
        ax[r, 0].imshow(photos[r])
        ax[r, 1].imshow(gts[r], cmap="jet", vmin=0, vmax=vmax)
        ax[r, 0].set_xlabel(f"{counts[r]['true']:.0f} people", color=INK)
        ax[r, 1].set_xlabel(f"Count {counts[r]['true']:.0f}", color=INK)
        for c, m in enumerate(MODELS, start=2):
            ax[r, c].imshow(np.clip(preds[m][r], 0, None), cmap="jet", vmin=0, vmax=vmax)
            ax[r, c].set_xlabel(f"Count {counts[r][m]:.0f}", color=INK)
        for a in ax[r]:
            a.set_xticks([])
            a.set_yticks([])
            for s in a.spines.values():
                s.set_visible(False)
    for a, t in zip(ax[0], cols):
        a.set_title(t, color=INK)
    fig.tight_layout(h_pad=0.6, w_pad=0.4)
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "density_maps.pdf", bbox_inches="tight", metadata={"CreationDate": None})
    fig.savefig(out / "density_maps.png", bbox_inches="tight", dpi=200)
    plt.close(fig)

    (out / "density_maps.json").write_text(json.dumps(counts, indent=2) + "\n")
    maps = {}
    for k, n in enumerate(names):
        stem = n.split(".rf.")[0]
        maps[f"{stem}__ground_truth"] = gts[k].astype(np.float16)
        for m in MODELS:
            maps[f"{stem}__{m.replace('+', 'p')}"] = preds[m][k].astype(np.float16)
    np.savez_compressed(out / "density_maps.npz", **maps)
    for c in counts:
        print(c)
    print(f"saved density_maps.pdf, .png, .json and .npz to {out}")


if __name__ == "__main__":
    main()
