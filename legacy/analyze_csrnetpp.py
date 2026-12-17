"""
analyze_csrnetpp.py — Comprehensive post-hoc analysis of trained CSRNet++.

NO RETRAINING needed — uses the already-trained ./checkpoints_csrnetpp/best.pt.

Adds these analyses on top of standard MAE/RMSE:

1. DENSITY-STRATIFIED MAE
   Splits the test set into crowd-density bins and computes MAE per bin.
   Shows where the model performs best/worst across crowd sizes.

2. ERROR DISTRIBUTION
   Statistical summary of errors (mean, median, std, percentiles).
   Reveals whether the model has systematic bias (over/under-counting).

3. CALIBRATION ANALYSIS
   Pearson correlation, R^2, slope/intercept of best-fit line.
   Shows whether predicted counts track GT proportionally or with bias.

4. FAILURE & SUCCESS CASES
   Identifies worst-5 and best-5 predictions with per-image details
   for thesis "Discussion / Limitations" section.

5. ERROR BAND ACCURACY
   Percentage of images within 5%/10%/25%/50% error bands.

6. PLOTS (saved as PNGs)
   - Predicted vs GT scatter plot with best-fit line
   - Error histogram (signed errors, shows bias direction)
   - Per-density-bin error bars
   - Bland-Altman plot (agreement analysis)

Output:
  - Comprehensive console report
  - JSON file with all metrics
  - 4 PNG plots in --plot-dir
"""

from __future__ import annotations
import argparse, json, math
from pathlib import Path

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from dataset_csrnetpp import build_dataloader
from model_csrnetpp import CSRNetPP


# ----------------------------------------------------------------------
# Predictions
# ----------------------------------------------------------------------
@torch.no_grad()
def predict_all(model, loader, device):
    """Run inference on every image; return list of dicts."""
    model.eval()
    results = []
    for i, batch in enumerate(loader):
        image = batch["image"].unsqueeze(0).to(device)
        gt_count = float(batch["count"])
        pred = model(image)
        pred_count = float(pred.sum().item())

        img_info = loader.dataset._image_list[i]
        results.append({
            "image_name": img_info["file_name"],
            "gt_count":   gt_count,
            "pred_count": pred_count,
            "signed_err": pred_count - gt_count,
            "abs_err":    abs(pred_count - gt_count),
            "rel_err":    abs(pred_count - gt_count) / gt_count * 100
                           if gt_count > 0 else 0.0,
        })
        if (i + 1) % 50 == 0:
            print(f"  {i+1}/{len(loader)} ...")
    return results


# ----------------------------------------------------------------------
# Analyses
# ----------------------------------------------------------------------
def density_stratified_mae(results, bins=None):
    """Group images by GT count and compute MAE per bin."""
    if bins is None:
        bins = [(0, 50), (50, 150), (150, 300), (300, float("inf"))]
    bin_labels = []
    bin_data = []
    for low, high in bins:
        if high == float("inf"):
            label = f">={int(low)}"
        else:
            label = f"{int(low)}-{int(high)}"
        subset = [r for r in results if low <= r["gt_count"] < high]
        bin_labels.append(label)
        if subset:
            abs_errs = [r["abs_err"] for r in subset]
            rel_errs = [r["rel_err"] for r in subset]
            bin_data.append({
                "label":   label,
                "n":       len(subset),
                "mae":     float(np.mean(abs_errs)),
                "rmse":    float(np.sqrt(np.mean([e * e for e in abs_errs]))),
                "rel_mae": float(np.mean(rel_errs)),
                "mean_gt": float(np.mean([r["gt_count"] for r in subset])),
            })
        else:
            bin_data.append({
                "label": label, "n": 0,
                "mae": float("nan"), "rmse": float("nan"),
                "rel_mae": float("nan"), "mean_gt": float("nan"),
            })
    return bin_data


def error_distribution(results):
    """Signed and absolute error statistics."""
    signed = np.array([r["signed_err"] for r in results])
    absol = np.array([r["abs_err"] for r in results])
    return {
        "signed": {
            "mean":   float(signed.mean()),
            "median": float(np.median(signed)),
            "std":    float(signed.std()),
            "min":    float(signed.min()),
            "max":    float(signed.max()),
            "q25":    float(np.percentile(signed, 25)),
            "q75":    float(np.percentile(signed, 75)),
        },
        "absolute": {
            "mean":   float(absol.mean()),
            "median": float(np.median(absol)),
            "std":    float(absol.std()),
            "q90":    float(np.percentile(absol, 90)),
            "q95":    float(np.percentile(absol, 95)),
            "q99":    float(np.percentile(absol, 99)),
        },
        "interpretation": {
            "bias_direction": "over-counting" if signed.mean() > 0 else "under-counting",
            "bias_magnitude": float(abs(signed.mean())),
        },
    }


def calibration_analysis(results):
    """Linear fit predicted vs GT counts."""
    gt = np.array([r["gt_count"] for r in results])
    pred = np.array([r["pred_count"] for r in results])
    if len(gt) < 2:
        return {"slope": float("nan"), "intercept": float("nan"),
                "r_squared": float("nan"), "pearson_r": float("nan")}
    slope, intercept = np.polyfit(gt, pred, 1)
    pearson = float(np.corrcoef(pred, gt)[0, 1])
    ss_res = float(np.sum((gt - pred) ** 2))
    ss_tot = float(np.sum((gt - gt.mean()) ** 2))
    r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
    return {
        "slope":     float(slope),       # ideal = 1.0
        "intercept": float(intercept),   # ideal = 0.0
        "r_squared": float(r2),          # ideal = 1.0
        "pearson_r": pearson,
    }


def error_band_accuracy(results):
    """% of images within X% error of GT."""
    rel = np.array([r["rel_err"] for r in results if r["gt_count"] > 0])
    bands = [5, 10, 15, 25, 50, 100]
    return {f"within_{b}_pct": float(np.mean(rel < b) * 100) for b in bands}


def find_failure_success(results, n=5):
    """Worst N and best N predictions (by absolute error)."""
    sorted_by_err = sorted(results, key=lambda r: r["abs_err"], reverse=True)
    return {
        "worst": sorted_by_err[:n],
        "best":  sorted_by_err[-n:][::-1],
    }


# ----------------------------------------------------------------------
# Plots
# ----------------------------------------------------------------------
def plot_scatter(results, out_path, fit):
    gt = np.array([r["gt_count"] for r in results])
    pred = np.array([r["pred_count"] for r in results])
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.scatter(gt, pred, alpha=0.6, s=30, edgecolor="navy", facecolor="lightblue")
    lim = max(gt.max(), pred.max()) * 1.05
    ax.plot([0, lim], [0, lim], "r--", linewidth=2, label="Perfect (y = x)")
    ax.plot([0, lim],
            [fit["intercept"], fit["slope"] * lim + fit["intercept"]],
            "g-", linewidth=2,
            label=f"Best fit: y={fit['slope']:.2f}x+{fit['intercept']:.1f}")
    ax.set_xlabel("Ground Truth Count", fontsize=12)
    ax.set_ylabel("Predicted Count", fontsize=12)
    ax.set_title(f"Predicted vs Ground Truth (R² = {fit['r_squared']:.4f})",
                 fontsize=14)
    ax.legend(fontsize=11); ax.grid(alpha=0.3)
    ax.set_xlim(0, lim); ax.set_ylim(0, lim); ax.set_aspect("equal")
    plt.tight_layout(); plt.savefig(out_path, dpi=150); plt.close()
    print(f"Saved scatter plot: {out_path}")


def plot_error_histogram(results, out_path):
    signed = np.array([r["signed_err"] for r in results])
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.hist(signed, bins=40, color="steelblue", edgecolor="navy", alpha=0.8)
    ax.axvline(0, color="red", linestyle="--", linewidth=2,
               label=f"Zero error (perfect)")
    ax.axvline(signed.mean(), color="green", linestyle="-", linewidth=2,
               label=f"Mean = {signed.mean():.2f}")
    ax.axvline(np.median(signed), color="orange", linestyle="-", linewidth=2,
               label=f"Median = {np.median(signed):.2f}")
    ax.set_xlabel("Signed Error (Predicted − Ground Truth)", fontsize=12)
    ax.set_ylabel("Number of Images", fontsize=12)
    ax.set_title("Error Distribution Histogram", fontsize=14)
    ax.legend(fontsize=11); ax.grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(out_path, dpi=150); plt.close()
    print(f"Saved error histogram: {out_path}")


def plot_stratified_bars(bin_data, out_path):
    labels = [b["label"] for b in bin_data]
    maes = [b["mae"] for b in bin_data]
    counts = [b["n"] for b in bin_data]
    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.bar(labels, maes, color="steelblue", edgecolor="navy", alpha=0.8)
    for bar, c in zip(bars, counts):
        h = bar.get_height()
        if not math.isnan(h):
            ax.text(bar.get_x() + bar.get_width() / 2, h,
                    f"n={c}\nMAE={h:.1f}", ha="center", va="bottom", fontsize=10)
    ax.set_xlabel("Crowd Density Bin (people per image)", fontsize=12)
    ax.set_ylabel("MAE (lower = better)", fontsize=12)
    ax.set_title("Performance by Crowd Density", fontsize=14)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout(); plt.savefig(out_path, dpi=150); plt.close()
    print(f"Saved stratified plot: {out_path}")


def plot_bland_altman(results, out_path):
    gt = np.array([r["gt_count"] for r in results])
    pred = np.array([r["pred_count"] for r in results])
    mean_vals = (gt + pred) / 2
    diff = pred - gt
    mean_diff = diff.mean()
    sd_diff = diff.std()
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.scatter(mean_vals, diff, alpha=0.6, s=30,
               edgecolor="navy", facecolor="lightblue")
    ax.axhline(mean_diff, color="red", linestyle="-", linewidth=2,
               label=f"Mean diff = {mean_diff:.2f}")
    ax.axhline(mean_diff + 1.96 * sd_diff, color="orange", linestyle="--",
               linewidth=2, label=f"+1.96 SD = {mean_diff + 1.96*sd_diff:.2f}")
    ax.axhline(mean_diff - 1.96 * sd_diff, color="orange", linestyle="--",
               linewidth=2, label=f"-1.96 SD = {mean_diff - 1.96*sd_diff:.2f}")
    ax.axhline(0, color="black", linestyle=":", linewidth=1)
    ax.set_xlabel("Mean of GT and Predicted Counts", fontsize=12)
    ax.set_ylabel("Predicted − GT (Signed Error)", fontsize=12)
    ax.set_title("Bland-Altman Plot (Agreement Analysis)", fontsize=14)
    ax.legend(fontsize=10); ax.grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(out_path, dpi=150); plt.close()
    print(f"Saved Bland-Altman plot: {out_path}")


# ----------------------------------------------------------------------
# Report
# ----------------------------------------------------------------------
def print_report(results, bins, dist, calib, bands, cases):
    print(f"\n{'='*72}")
    print(f"  COMPREHENSIVE ANALYSIS OF CSRNet++ ({len(results)} test images)")
    print(f"{'='*72}")

    # ---- Overall MAE / RMSE ----
    abs_errs = np.array([r["abs_err"] for r in results])
    print(f"\n--- Overall ---")
    print(f"  MAE  = {abs_errs.mean():.2f}")
    print(f"  RMSE = {np.sqrt((abs_errs**2).mean()):.2f}")

    # ---- Density-stratified MAE ----
    print(f"\n--- Density-Stratified MAE ---")
    print(f"  {'Bin':12s} {'N':>5s} {'Mean GT':>10s} {'MAE':>10s} {'RelMAE%':>10s}")
    print("  " + "-" * 50)
    for b in bins:
        if b["n"] > 0:
            print(f"  {b['label']:12s} {b['n']:>5d} "
                  f"{b['mean_gt']:>10.1f} {b['mae']:>10.2f} {b['rel_mae']:>10.2f}")
        else:
            print(f"  {b['label']:12s} {b['n']:>5d}  (no images)")

    # ---- Error Distribution ----
    print(f"\n--- Signed Error Distribution ---")
    s = dist["signed"]
    print(f"  Mean   : {s['mean']:>+8.2f}")
    print(f"  Median : {s['median']:>+8.2f}")
    print(f"  Std    : {s['std']:>+8.2f}")
    print(f"  Min    : {s['min']:>+8.2f}")
    print(f"  Max    : {s['max']:>+8.2f}")
    print(f"  Q25    : {s['q25']:>+8.2f}")
    print(f"  Q75    : {s['q75']:>+8.2f}")
    print(f"\n  Interpretation: Model is {dist['interpretation']['bias_direction']} "
          f"by {dist['interpretation']['bias_magnitude']:.2f} on average")

    # ---- Calibration ----
    print(f"\n--- Calibration (linear fit: pred = slope * GT + intercept) ---")
    print(f"  Slope     : {calib['slope']:.4f}   (ideal = 1.0)")
    print(f"  Intercept : {calib['intercept']:.4f}   (ideal = 0.0)")
    print(f"  R²        : {calib['r_squared']:.4f}   (ideal = 1.0)")
    print(f"  Pearson r : {calib['pearson_r']:.4f}   (ideal = 1.0)")
    if abs(calib["slope"] - 1.0) < 0.1:
        cal_note = "Well calibrated"
    elif calib["slope"] > 1.0:
        cal_note = "Over-predicts proportionally"
    else:
        cal_note = "Under-predicts proportionally"
    print(f"  → {cal_note}")

    # ---- Error Band Accuracy ----
    print(f"\n--- Error Band Accuracy ---")
    for k, v in bands.items():
        pct_str = k.replace("within_", "").replace("_pct", "%")
        print(f"  Within {pct_str:>4s} error : {v:>5.1f}% of images")

    # ---- Failure/Success cases ----
    print(f"\n--- Top 5 WORST predictions ---")
    print(f"  {'Image':50s} {'GT':>6s} {'Pred':>8s} {'AbsErr':>8s} {'Rel%':>6s}")
    for r in cases["worst"]:
        name = r['image_name'][:48]
        print(f"  {name:50s} {r['gt_count']:>6.0f} {r['pred_count']:>8.1f} "
              f"{r['abs_err']:>8.1f} {r['rel_err']:>6.1f}")

    print(f"\n--- Top 5 BEST predictions ---")
    print(f"  {'Image':50s} {'GT':>6s} {'Pred':>8s} {'AbsErr':>8s} {'Rel%':>6s}")
    for r in cases["best"]:
        name = r['image_name'][:48]
        print(f"  {name:50s} {r['gt_count']:>6.0f} {r['pred_count']:>8.1f} "
              f"{r['abs_err']:>8.1f} {r['rel_err']:>6.1f}")

    print(f"\n{'='*72}")


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--split", default="test", choices=["valid", "test"])
    ap.add_argument("--checkpoint", default="./checkpoints_csrnetpp/best.pt")
    ap.add_argument("--out-json", default="analysis_csrnetpp.json")
    ap.add_argument("--plot-dir", default="./analysis_plots")
    ap.add_argument("--num-workers", type=int, default=4)
    args = ap.parse_args()

    plot_dir = Path(args.plot_dir)
    plot_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model = CSRNetPP(pretrained=False).to(device)
    model.load_state_dict(ckpt["model"])
    print(f"Loaded checkpoint: {args.checkpoint}")
    if "best_mae" in ckpt:
        print(f"  Best val MAE during training: {ckpt['best_mae']:.2f}")

    loader = build_dataloader(args.data_root, args.split,
                              batch_size=1, num_workers=args.num_workers)
    print(f"\nRunning predictions on {len(loader.dataset)} {args.split} images...\n")
    results = predict_all(model, loader, device)

    # Compute analyses
    bins  = density_stratified_mae(results)
    dist  = error_distribution(results)
    calib = calibration_analysis(results)
    bands = error_band_accuracy(results)
    cases = find_failure_success(results, n=5)

    # Console report
    print_report(results, bins, dist, calib, bands, cases)

    # Plots
    print(f"\n--- Saving plots to {plot_dir}/ ---")
    plot_scatter(results, plot_dir / "scatter.png", calib)
    plot_error_histogram(results, plot_dir / "error_histogram.png")
    plot_stratified_bars(bins, plot_dir / "stratified_bars.png")
    plot_bland_altman(results, plot_dir / "bland_altman.png")

    # JSON
    out = {
        "n_images":           len(results),
        "split":              args.split,
        "checkpoint":         args.checkpoint,
        "overall": {
            "mae":  float(np.mean([r["abs_err"] for r in results])),
            "rmse": float(np.sqrt(np.mean([r["abs_err"]**2 for r in results]))),
        },
        "density_bins":         bins,
        "error_distribution":   dist,
        "calibration":          calib,
        "error_band_accuracy":  bands,
        "worst_cases":          cases["worst"],
        "best_cases":           cases["best"],
    }
    with open(args.out_json, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nFull analysis saved to: {args.out_json}")


if __name__ == "__main__":
    main()
