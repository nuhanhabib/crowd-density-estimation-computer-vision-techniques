"""Evaluation metrics, ported from the original evaluate_csrnetpp.py so the
numbers are computed exactly as in the thesis (Sec 4.11).

Note on PSNR / SSIM: as in the original code, both use the per-image maximum
of the ground-truth density map as the peak value (MAX in Eq 4.12, L in the
SSIM constants). This is kept for comparability with the thesis numbers.
"""

from __future__ import annotations

import math
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F


def _gaussian_window(window_size=11, sigma=1.5):
    coords = torch.arange(window_size, dtype=torch.float32) - window_size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    return (g / g.sum()).unsqueeze(0)


def ssim_score(pred: torch.Tensor, gt: torch.Tensor, window_size: int = 11) -> float:
    pred = pred[None, None].float()
    gt = gt[None, None].float()
    g = _gaussian_window(window_size).to(pred.device)
    w = (g.T @ g)[None, None]
    pad = window_size // 2
    mu_p, mu_g = F.conv2d(pred, w, padding=pad), F.conv2d(gt, w, padding=pad)
    s_p = F.conv2d(pred * pred, w, padding=pad) - mu_p * mu_p
    s_g = F.conv2d(gt * gt, w, padding=pad) - mu_g * mu_g
    s_pg = F.conv2d(pred * gt, w, padding=pad) - mu_p * mu_g
    L = float(max(gt.max().item(), 1e-6))
    C1, C2 = (0.01 * L) ** 2, (0.03 * L) ** 2
    num = (2 * mu_p * mu_g + C1) * (2 * s_pg + C2)
    den = (mu_p * mu_p + mu_g * mu_g + C1) * (s_p + s_g + C2)
    return float((num / den).mean().item())


def psnr_score(pred: torch.Tensor, gt: torch.Tensor) -> float:
    mse = float(((pred - gt) ** 2).mean().item())
    if mse <= 1e-12:
        return 100.0
    max_val = float(max(gt.max().item(), 1e-6))
    return 20.0 * math.log10(max_val) - 10.0 * math.log10(mse)


def game_score(pred: torch.Tensor, gt: torch.Tensor, level: int = 0) -> float:
    """Sum over a 2^L x 2^L grid of |pred count - gt count| for one image."""
    if level == 0:
        return float(abs(pred.sum().item() - gt.sum().item()))
    n = 2 ** level
    H, W = pred.shape
    hs, ws = H // n, W // n
    err = 0.0
    for i in range(n):
        for j in range(n):
            y0, y1 = i * hs, ((i + 1) * hs if i < n - 1 else H)
            x0, x1 = j * ws, ((j + 1) * ws if j < n - 1 else W)
            err += abs(float(pred[y0:y1, x0:x1].sum()) - float(gt[y0:y1, x0:x1].sum()))
    return err


def per_image_metrics(pred_density: torch.Tensor, gt_density: torch.Tensor,
                      gt_count: float) -> Dict[str, float]:
    """pred_density / gt_density: (H, W) tensors at the same resolution."""
    pred_count = float(pred_density.sum().item())
    return {
        "gt_count": gt_count,
        "pred_count": pred_count,
        "signed_err": pred_count - gt_count,
        "abs_err": abs(pred_count - gt_count),
        "rel_err": abs(pred_count - gt_count) / gt_count * 100 if gt_count > 0 else 0.0,
        "psnr": psnr_score(pred_density, gt_density),
        "ssim": ssim_score(pred_density, gt_density),
        "game_1": game_score(pred_density, gt_density, 1),
        "game_2": game_score(pred_density, gt_density, 2),
        "game_3": game_score(pred_density, gt_density, 3),
    }


def summarize(rows: List[Dict[str, float]]) -> Dict[str, float]:
    """Aggregate per-image rows into the thesis metric suite."""
    pa = np.array([r["pred_count"] for r in rows], dtype=np.float64)
    ga = np.array([r["gt_count"] for r in rows], dtype=np.float64)
    err = pa - ga
    mae = float(np.mean(np.abs(err)))
    nz = ga > 0
    rel = np.abs(err[nz]) / ga[nz]
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((ga - ga.mean()) ** 2))
    return {
        "n_images": len(rows),
        "mean_gt_count": float(ga.mean()),
        "mean_pred_count": float(pa.mean()),
        "mae": mae,
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "mape_percent": float(np.mean(rel) * 100) if nz.any() else float("nan"),
        "nae": mae / max(float(ga.mean()), 1e-6),
        "game_1": float(np.mean([r["game_1"] for r in rows])),
        "game_2": float(np.mean([r["game_2"] for r in rows])),
        "game_3": float(np.mean([r["game_3"] for r in rows])),
        "r_squared": 1.0 - ss_res / max(ss_tot, 1e-12),
        "pearson_r": float(np.corrcoef(pa, ga)[0, 1]) if len(pa) > 1 else float("nan"),
        "psnr": float(np.mean([r["psnr"] for r in rows])),
        "ssim": float(np.mean([r["ssim"] for r in rows])),
        "pct_under_10": float(np.mean(rel < 0.10) * 100) if len(rel) else 0.0,
        "pct_under_25": float(np.mean(rel < 0.25) * 100) if len(rel) else 0.0,
        "pct_under_50": float(np.mean(rel < 0.50) * 100) if len(rel) else 0.0,
    }


@torch.no_grad()
def evaluate_model(model, loader, device, full: bool = True, log_every: int = 0):
    """Run the model on an evaluation loader (batch size 1, unbatched items).

    full=False only computes counts (fast validation during training).
    Returns (summary, per-image rows).
    """
    model.eval()
    rows = []
    for i, item in enumerate(loader):
        image = item["image"].unsqueeze(0).to(device)
        gt = item["density"].to(device)[0]
        pred = model(image)[0, 0]
        if pred.shape != gt.shape:  # safety: models output stride-8 maps
            pred = pred[: gt.shape[0], : gt.shape[1]]
        gt_count = float(item["count"])
        if full:
            row = per_image_metrics(pred.float(), gt.float(), gt_count)
        else:
            pc = float(pred.sum().item())
            row = {"gt_count": gt_count, "pred_count": pc, "signed_err": pc - gt_count,
                   "abs_err": abs(pc - gt_count)}
        row["name"] = item["name"]
        rows.append(row)
        if log_every and (i + 1) % log_every == 0:
            print(f"  {i + 1}/{len(loader)} ...", flush=True)
    if full:
        return summarize(rows), rows
    err = np.array([r["signed_err"] for r in rows])
    return {"n_images": len(rows), "mae": float(np.abs(err).mean()),
            "rmse": float(np.sqrt((err ** 2).mean()))}, rows
