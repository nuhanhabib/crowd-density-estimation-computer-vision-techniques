"""Post-hoc statistical analysis and thesis figures (scatter, error
histogram, density-stratified MAE, Bland-Altman). Ported from the original
analyze_csrnetpp.py; works on the per-image rows written by scripts/eval.py.
"""

from __future__ import annotations

import math

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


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

