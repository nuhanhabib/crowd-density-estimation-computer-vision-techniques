"""Collect every evaluated run into the thesis results tables.

    python scripts/collect_results.py                 # scans runs/
    python scripts/collect_results.py --runs runs runs/ablation --out results

Reads runs/**/metrics_test.json (written by scripts/eval.py) and the run's
train_summary.json, and writes results/results.md and results/results.csv:
one row per run with MAE, RMSE, PSNR, SSIM and the other metrics, next to
the number reported in the thesis and the difference. Runs are matched to
thesis rows by the config name (e.g. arbeitsplatz_csrnetpp_final).

Some test images are also in the training split (scripts/find_repeats.py lists
them in configs/data/<dataset>_test_repeats.csv). results/unseen.md and
results/unseen.csv report the repeated and the unseen test images separately,
from the saved per_image_test.csv files.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from crowdcount.metrics.counting import summarize  # noqa: E402

# Thesis Tables 5.1 / 5.2 / 5.3 (test split).
THESIS = {
    "jhu_mambavision_count": ("JHU-CROWD++", "MambaVision-Count", 137.78, 464.73, 20.19, 0.5906),
    "jhu_csrnet_baseline": ("JHU-CROWD++", "CSRNet", 105.21, 366.89, 19.87, 0.49),
    "jhu_csrnetpp": ("JHU-CROWD++", "CSRNet++", 85.56, 350.93, 23.74, 0.7563),
    "arbeitsplatz_hybrid_csrnet": ("Arbeitsplatz", "First Hybrid CSRNet", 39.06, 70.25, 20.93, 0.5671),
    "arbeitsplatz_csrnet_baseline": ("Arbeitsplatz", "CSRNet", 33.82, 64.18, 21.99, 0.6176),
    "arbeitsplatz_csrnetpp_l1_ssim_count": ("Arbeitsplatz", "CSRNet++ (L1+SSIM+count)",
                                            38.50, 72.26, 10.54, 0.7258),
    "arbeitsplatz_csrnetpp_final": ("Arbeitsplatz", "CSRNet++ (final)", 24.82, 51.83, 23.50, 0.7445),
    "arbeitsplatz_csrnetpp_improved": ("Arbeitsplatz", "CSRNet++ (steadier training)",
                                       None, None, None, None),
    "arbeitsplatz_mambavision_count": ("Arbeitsplatz", "MambaVision-Count", None, None, None, None),
}
EXTRA = ["mape_percent", "nae", "game_1", "game_2", "game_3", "r_squared", "pearson_r",
         "pct_under_10", "pct_under_25", "pct_under_50"]


def run_name(run_dir: Path) -> str:
    cfg = run_dir / "config.yaml"
    if cfg.exists():
        return (yaml.safe_load(cfg.read_text()) or {}).get("name", run_dir.name)
    return run_dir.name


def fmt(x, nd=2):
    return "" if x is None or x == "" else f"{x:.{nd}f}"


def load_repeats(dataset: str):
    """Names of the test images that are also in train, or None if not checked."""
    path = REPO / f"configs/data/{dataset}_test_repeats.csv"
    if not path.exists():
        return None
    with open(path, newline="") as f:
        return {r["test_image"] for r in csv.DictReader(f)}


def unseen_table(per_image, repeats):
    """Metrics of the (unseen, repeated) test images of one run."""
    with open(per_image, newline="") as f:
        rows = [{k: v if k == "name" else float(v) for k, v in r.items()}
                for r in csv.DictReader(f)]
    missing = repeats - {r["name"] for r in rows}
    if missing:
        raise ValueError(f"{per_image}: {len(missing)} repeated images are not in this test set")
    return (summarize([r for r in rows if r["name"] not in repeats]),
            summarize([r for r in rows if r["name"] in repeats]))


def write_unseen(found, out: Path):
    """found: [(dataset, label, run folder)] of every evaluated run."""
    rows = []
    for dataset, label, run in found:
        repeats = load_repeats(dataset.lower().split("-")[0])
        per_image = run / "per_image_test.csv"
        if not repeats or not per_image.exists():
            continue
        for part, m in zip(("unseen", "repeated"), unseen_table(per_image, repeats)):
            rows.append({"dataset": dataset, "model": label, "images": part, **m})
    if not rows:
        return
    with open(out / "unseen.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    lines = ["# Results on unseen test images", "",
             "Some test photos are also in the training folder, as colour or greyscale copies.",
             "\"Unseen\" leaves those photos out. The models were not retrained or tested again:",
             "both parts come from the saved per-image results.", "",
             "| Dataset | Model | Test images | Number | MAE | RMSE | PSNR | SSIM |",
             "|---|---|---|---|---|---|---|---|"]
    for part in ("unseen", "repeated"):
        for r in rows:
            if r["images"] == part:
                lines.append(f"| {r['dataset']} | {r['model']} | {part} | {r['n_images']} | "
                             f"{fmt(r['mae'])} | {fmt(r['rmse'])} | {fmt(r['psnr'])} | "
                             f"{fmt(r['ssim'], 4)} |")
    (out / "unseen.md").write_text("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", default=["runs"])
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    rows = []
    for base in map(Path, args.runs):
        for mfile in sorted(base.rglob("metrics_test.json")):
            run = mfile.parent
            m = json.loads(mfile.read_text())["metrics"]
            name = run_name(run)
            ds, label, t_mae, t_rmse, t_psnr, t_ssim = THESIS.get(
                name, (json.loads(mfile.read_text()).get("dataset", "?"), name,
                       None, None, None, None))
            summ = run / "train_summary.json"
            s = json.loads(summ.read_text()) if summ.exists() else {}
            rows.append({
                "dataset": ds, "model": label, "run": str(run),
                "epochs": s.get("epochs"), "best_epoch": s.get("best_epoch"),
                "best_val_mae": s.get("best_val_mae"),
                "mae": m["mae"], "thesis_mae": t_mae,
                "diff_mae": m["mae"] - t_mae if t_mae is not None else None,
                "rmse": m["rmse"], "thesis_rmse": t_rmse,
                "psnr": m["psnr"], "thesis_psnr": t_psnr,
                "ssim": m["ssim"], "thesis_ssim": t_ssim,
                **{k: m.get(k) for k in EXTRA},
            })
    if not rows:
        print("no metrics_test.json found; run scripts/eval.py on each best.pt first")
        return

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    lines = ["# Results (test split)", "",
             "| Dataset | Model | MAE (thesis) | RMSE (thesis) | PSNR (thesis) | SSIM (thesis) "
             "| Best val MAE (epoch) |",
             "|---|---|---|---|---|---|---|"]
    for r in sorted(rows, key=lambda r: (r["dataset"], -(r["thesis_mae"] or 0))):
        def pair(k, nd=2):
            t = r[f"thesis_{k}"]
            return f"{fmt(r[k], nd)} ({fmt(t, nd) if t is not None else '-'})"
        val = (f"{fmt(r['best_val_mae'])} ({r['best_epoch']})"
               if r["best_val_mae"] is not None else "")
        lines.append(f"| {r['dataset']} | {r['model']} | {pair('mae')} | {pair('rmse')} | "
                     f"{pair('psnr')} | {pair('ssim', 4)} | {val} |")
    lines += ["", "## Other metrics", "",
              "| Model | MAPE % | NAE | GAME(1) | GAME(2) | GAME(3) | R^2 | r | <10% | <25% | <50% |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['dataset']} {r['model']} | " + " | ".join(
            fmt(r[k], 4 if k in ("nae", "r_squared", "pearson_r") else 2) for k in EXTRA) + " |")
    (out / "results.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nsaved {out / 'results.md'} and {out / 'results.csv'}")
    write_unseen([(r["dataset"], r["model"], Path(r["run"])) for r in rows], out)


if __name__ == "__main__":
    main()
