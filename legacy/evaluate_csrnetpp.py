"""
evaluate_csrnetpp.py — Evaluate CSRNet++ on Roboflow dataset.

Same comprehensive metrics as evaluate_roboflow_full.py:
  - Count: MAE, RMSE, MAPE, NAE
  - Spatial: GAME(1), GAME(2), GAME(3)
  - Correlation: R^2, Pearson r
  - Density-map quality: PSNR, SSIM
  - Per-image buckets: % within 10/25/50% error
  - Auto comparison vs baseline CSRNet test result (MAE 33.82)
"""

from __future__ import annotations
import argparse, json, math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from dataset_csrnetpp import build_dataloader
from model_csrnetpp import CSRNetPP


# ---- helpers --------------------------------------------------------
def gaussian_window(window_size=11, sigma=1.5):
    coords = torch.arange(window_size, dtype=torch.float32) - window_size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    return (g / g.sum()).unsqueeze(0)


def ssim_score(pred, gt, window_size=11):
    pred = pred.unsqueeze(0).unsqueeze(0).float()
    gt = gt.unsqueeze(0).unsqueeze(0).float()
    g_1d = gaussian_window(window_size).to(pred.device)
    window = (g_1d.T @ g_1d).unsqueeze(0).unsqueeze(0)
    mu_p = F.conv2d(pred, window, padding=window_size // 2)
    mu_g = F.conv2d(gt, window, padding=window_size // 2)
    mu_p_sq, mu_g_sq, mu_pg = mu_p * mu_p, mu_g * mu_g, mu_p * mu_g
    sigma_p_sq = F.conv2d(pred * pred, window, padding=window_size // 2) - mu_p_sq
    sigma_g_sq = F.conv2d(gt * gt, window, padding=window_size // 2) - mu_g_sq
    sigma_pg = F.conv2d(pred * gt, window, padding=window_size // 2) - mu_pg
    L = float(max(gt.max().item(), 1e-6))
    C1, C2 = (0.01 * L) ** 2, (0.03 * L) ** 2
    num = (2 * mu_pg + C1) * (2 * sigma_pg + C2)
    den = (mu_p_sq + mu_g_sq + C1) * (sigma_p_sq + sigma_g_sq + C2)
    return float((num / den).mean().item())


def psnr_score(pred, gt):
    mse = float(((pred - gt) ** 2).mean().item())
    if mse <= 1e-12: return 100.0
    max_val = float(max(gt.max().item(), 1e-6))
    return 20.0 * math.log10(max_val) - 10.0 * math.log10(mse)


def game_score(pred_density, gt_density, level=0):
    if level == 0:
        return float(abs(pred_density.sum().item() - gt_density.sum().item()))
    n = 2 ** level
    H, W = pred_density.shape
    hs, ws = H // n, W // n
    err = 0.0
    for i in range(n):
        for j in range(n):
            y0, y1 = i * hs, (i + 1) * hs if i < n - 1 else H
            x0, x1 = j * ws, (j + 1) * ws if j < n - 1 else W
            p = float(pred_density[y0:y1, x0:x1].sum().item())
            g = float(gt_density[y0:y1, x0:x1].sum().item())
            err += abs(p - g)
    return err


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    preds, gts, abs_es, sq_es, psnrs, ssims = [], [], [], [], [], []
    games = {1: [], 2: [], 3: []}
    for i, batch in enumerate(loader):
        image = batch["image"].unsqueeze(0).to(device)
        gt_density = batch["density"].to(device).squeeze(0).squeeze(0)
        gt_count = float(batch["count"])
        pred = model(image)
        pred_count = float(pred.sum().item())
        pred_density = pred.squeeze(0).squeeze(0)
        preds.append(pred_count); gts.append(gt_count)
        e = pred_count - gt_count
        abs_es.append(abs(e)); sq_es.append(e * e)
        psnrs.append(psnr_score(pred_density, gt_density))
        ssims.append(ssim_score(pred_density, gt_density))
        for L in (1, 2, 3):
            games[L].append(game_score(pred_density, gt_density, level=L))
        if (i + 1) % 50 == 0:
            print(f"  {i+1}/{len(loader)} ...")

    n = max(len(abs_es), 1)
    pa = np.array(preds); ga = np.array(gts)
    mae = float(np.mean(abs_es))
    rmse = float(np.sqrt(np.mean(sq_es)))
    nz = ga > 0
    mape = float(np.mean(np.abs(pa[nz] - ga[nz]) / ga[nz]) * 100) if nz.sum() else float("nan")
    nae = mae / max(float(ga.mean()), 1e-6)
    pear = float(np.corrcoef(pa, ga)[0, 1]) if len(pa) > 1 else float("nan")
    ss_res = float(np.sum((ga - pa) ** 2))
    ss_tot = float(np.sum((ga - ga.mean()) ** 2))
    r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
    rel = np.abs(pa[nz] - ga[nz]) / ga[nz]
    return {
        "n_images": n,
        "mean_gt_count": float(ga.mean()), "mean_pred_count": float(pa.mean()),
        "mae": mae, "rmse": rmse, "mape_percent": mape, "nae": nae,
        "game_1": float(np.mean(games[1])),
        "game_2": float(np.mean(games[2])),
        "game_3": float(np.mean(games[3])),
        "r_squared": r2, "pearson_r": pear,
        "psnr": float(np.mean(psnrs)), "ssim": float(np.mean(ssims)),
        "pct_under_10": float(np.mean(rel < 0.10) * 100) if len(rel) else 0.0,
        "pct_under_25": float(np.mean(rel < 0.25) * 100) if len(rel) else 0.0,
        "pct_under_50": float(np.mean(rel < 0.50) * 100) if len(rel) else 0.0,
    }


def print_report(m, split, baseline):
    print(f"\n{'='*70}")
    print(f"  CSRNet++ EVALUATION ({split} split, {m['n_images']} images)")
    print(f"{'='*70}")
    print(f"\n--- Count metrics (lower=better) ---")
    print(f"  MAE  : {m['mae']:.2f}")
    print(f"  RMSE : {m['rmse']:.2f}")
    print(f"  MAPE : {m['mape_percent']:.2f}%")
    print(f"  NAE  : {m['nae']:.4f}")
    print(f"\n--- Spatial GAME (lower=better) ---")
    print(f"  GAME(1) 2x2 : {m['game_1']:.2f}")
    print(f"  GAME(2) 4x4 : {m['game_2']:.2f}")
    print(f"  GAME(3) 8x8 : {m['game_3']:.2f}")
    print(f"\n--- Correlation (higher=better) ---")
    print(f"  R^2       : {m['r_squared']:.4f}")
    print(f"  Pearson r : {m['pearson_r']:.4f}")
    print(f"\n--- Density-map quality (higher=better) ---")
    print(f"  PSNR : {m['psnr']:.4f}")
    print(f"  SSIM : {m['ssim']:.4f}")
    print(f"\n--- Per-image accuracy ---")
    print(f"  Within 10% : {m['pct_under_10']:.1f}%")
    print(f"  Within 25% : {m['pct_under_25']:.1f}%")
    print(f"  Within 50% : {m['pct_under_50']:.1f}%")

    print(f"\n{'='*70}")
    print(f"  IMPROVEMENT OVER BASELINE CSRNet (test split)")
    print(f"{'='*70}")
    print(f"{'Metric':25s} {'Baseline':>12s} {'CSRNet++':>12s} {'Diff':>15s}")
    print("-" * 70)
    for k, label, low_is_better in [
        ("mae",  "MAE",  True),
        ("rmse", "RMSE", True),
        ("psnr", "PSNR", False),
        ("ssim", "SSIM", False),
    ]:
        bv = baseline.get(k, float("nan"))
        nv = m.get(k, float("nan"))
        diff = nv - bv
        pct = (diff / bv * 100) if (bv and not math.isnan(bv)) else float("nan")
        improved = (diff < 0 and low_is_better) or (diff > 0 and not low_is_better)
        mark = "BETTER" if improved else "WORSE "
        sign = "+" if diff >= 0 else ""
        print(f"{label:25s} {bv:>12.4f} {nv:>12.4f} {sign}{pct:>+7.2f}%  {mark}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--split", default="test", choices=["valid", "test"])
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out-json", default="results_csrnetpp.json")
    ap.add_argument("--num-workers", type=int, default=4)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model = CSRNetPP(pretrained=False).to(device)
    model.load_state_dict(ckpt["model"])
    print(f"Loaded checkpoint: {args.checkpoint}")
    if "best_mae" in ckpt:
        print(f"  Best val MAE during training: {ckpt['best_mae']:.2f}")

    loader = build_dataloader(args.data_root, args.split,
                              batch_size=1, num_workers=args.num_workers)
    print(f"\nEvaluating on {args.split} split ({len(loader.dataset)} images)...")
    metrics = evaluate(model, loader, device)

    # Baseline reference (your earlier baseline test result on Roboflow)
    baseline = {
        "mae":  33.82,
        "rmse": 64.18,
        "psnr": 21.99,
        "ssim": 0.6176,
    }
    print_report(metrics, args.split, baseline=baseline)

    out = {
        "dataset": "roboflow_crowd_counting",
        "model": "CSRNet++",
        "split": args.split,
        "checkpoint": args.checkpoint,
        "metrics": metrics,
        "baseline_reference": baseline,
    }
    with open(args.out_json, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nResults saved to: {args.out_json}")


if __name__ == "__main__":
    main()
