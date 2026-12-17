"""
train_csrnetpp.py — Train CSRNet++ v2 on the Roboflow dataset.

Improvements over v1:
  + SSIM is computed on per-image normalized density (correct, since CSRNet
    density values are NOT in [0,1] — they sum to head count)
  + Count loss weight bumped to 0.05 (was 0.01) for stronger count supervision
  + Explicit gradient clipping (already present, but logged)

Loss:
    Lcombined = mse_scale * ( L1(pred, gt) + ssim_w * (1 - SSIM(pred_norm, gt_norm)) )
              + count_w   * mean(|sum(pred) - sum(gt)|)
"""

from __future__ import annotations
import argparse, os, time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR

from dataset_csrnetpp import build_dataloader
from model_csrnetpp import CSRNetPP, get_param_groups

try:
    from pytorch_msssim import ssim as _pms_ssim
    HAVE_MSSSIM = True
except ImportError:
    HAVE_MSSSIM = False


# ----------------------------------------------------------------------
# Manual SSIM fallback (used when pytorch_msssim is not installed)
# ----------------------------------------------------------------------
def _manual_ssim(pred: torch.Tensor, target: torch.Tensor,
                 window_size: int = 11, data_range: float = 1.0) -> torch.Tensor:
    """Differentiable SSIM on tensors of shape (B, 1, H, W).
    `data_range` should match the dynamic range of the inputs.
    """
    device, dtype = pred.device, pred.dtype
    coords = torch.arange(window_size, dtype=dtype, device=device) - window_size // 2
    g = torch.exp(-(coords ** 2) / (2 * 1.5 ** 2))
    g = g / g.sum()
    win_1d = g.view(1, 1, 1, -1)
    win_2d = win_1d.transpose(2, 3) * win_1d  # (1,1,W,W)
    C = pred.size(1)
    win_2d = win_2d.expand(C, 1, window_size, window_size)
    pad = window_size // 2

    mu_p = F.conv2d(pred, win_2d, padding=pad, groups=C)
    mu_t = F.conv2d(target, win_2d, padding=pad, groups=C)
    mu_p_sq = mu_p * mu_p
    mu_t_sq = mu_t * mu_t
    mu_pt = mu_p * mu_t
    sig_p_sq = F.conv2d(pred * pred, win_2d, padding=pad, groups=C) - mu_p_sq
    sig_t_sq = F.conv2d(target * target, win_2d, padding=pad, groups=C) - mu_t_sq
    sig_pt = F.conv2d(pred * target, win_2d, padding=pad, groups=C) - mu_pt

    C1 = (0.01 * data_range) ** 2
    C2 = (0.03 * data_range) ** 2
    num = (2 * mu_pt + C1) * (2 * sig_pt + C2)
    den = (mu_p_sq + mu_t_sq + C1) * (sig_p_sq + sig_t_sq + C2)
    return (num / den).mean()


def ssim_metric(pred, target, data_range=1.0):
    if HAVE_MSSSIM:
        return _pms_ssim(pred, target, data_range=data_range)
    return _manual_ssim(pred, target, data_range=data_range)


# ----------------------------------------------------------------------
# Combined Loss (FIXED: per-image normalized SSIM)
# ----------------------------------------------------------------------
class CombinedLoss(nn.Module):
    """L = scale * ( L1(pred, gt) + ssim_w * (1 - SSIM(pred_norm, gt_norm)) )
        + count_w * mean(|sum(pred) - sum(gt)|)

    KEY FIX (vs v1):
      CSRNet density maps are NOT in [0, 1]. Sums equal head count, and
      individual pixel values are tiny floats. Applying SSIM directly with
      data_range=1.0 is incorrect.

      Fix: normalize each density map per-image by its own max (or the
      batch-pair max), so SSIM operates on a comparable [0, 1] range.
      The L1 term still uses the raw density values.
    """
    def __init__(self, scale: float = 1000.0,
                 ssim_weight: float = 0.1, count_weight: float = 0.05):
        super().__init__()
        self.l1 = nn.L1Loss()
        self.scale = scale
        self.ssim_weight = ssim_weight
        self.count_weight = count_weight

    def _normalized_ssim(self, pred, target):
        """Normalize each (pred, target) pair so SSIM operates on [0, 1]."""
        B = pred.size(0)
        ssim_vals = []
        for b in range(B):
            p = pred[b:b+1]
            t = target[b:b+1]
            # Per-image normalization: divide by the joint max so both maps
            # share the same scale and lie in [0, 1] (assumes non-negative).
            joint_max = torch.max(p.max(), t.max()).clamp(min=1e-6)
            p_n = p / joint_max
            t_n = t / joint_max
            ssim_vals.append(ssim_metric(p_n, t_n, data_range=1.0))
        return torch.stack(ssim_vals).mean()

    def forward(self, pred, target):
        # L1 on raw density values
        l1 = self.l1(pred, target)

        # SSIM on per-image-normalized maps
        ssim_val = self._normalized_ssim(pred, target)
        ssim_loss = 1.0 - ssim_val

        # Count loss: directly anchors the integrated count
        pred_counts = pred.sum(dim=(1, 2, 3))
        gt_counts = target.sum(dim=(1, 2, 3))
        count_loss = torch.abs(pred_counts - gt_counts).mean()

        total = (self.scale * (l1 + self.ssim_weight * ssim_loss)
                 + self.count_weight * count_loss)
        return total, {
            "l1":        float(l1.item()),
            "ssim":      float(ssim_val.item()),
            "ssim_loss": float(ssim_loss.item()),
            "count":     float(count_loss.item()),
        }


# ----------------------------------------------------------------------
# Train / Val loops
# ----------------------------------------------------------------------
def train_one_epoch(model, loader, loss_fn, optimizer, device, epoch,
                    log_every=50, grad_clip=1.0):
    model.train()
    total_loss = 0.0
    sum_l1 = sum_ssim = sum_count = 0.0
    n = 0
    t0 = time.time()

    for step, batch in enumerate(loader):
        images = batch["image"].to(device, non_blocking=True)
        gt = batch["density"].to(device, non_blocking=True)

        pred = model(images)
        loss, parts = loss_fn(pred, gt)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        # Gradient clipping (stability)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
        optimizer.step()

        bs = images.size(0)
        n += bs
        total_loss += loss.item() * bs
        sum_l1 += parts["l1"] * bs
        sum_ssim += parts["ssim"] * bs
        sum_count += parts["count"] * bs

        if (step + 1) % log_every == 0:
            dt = time.time() - t0
            print(f"[epoch {epoch:3d} | step {step+1:5d}/{len(loader)}] "
                  f"loss={total_loss/n:.4f} "
                  f"(L1={sum_l1/n:.4f} SSIM={sum_ssim/n:.4f} "
                  f"count={sum_count/n:.4f}) "
                  f"({n/dt:.1f} img/s)")
    return total_loss / max(n, 1)


@torch.no_grad()
def validate(model, loader, device):
    model.eval()
    abs_errs, sq_errs = [], []
    for batch in loader:
        image = batch["image"].unsqueeze(0).to(device)
        gt_count = float(batch["count"])
        pred = model(image)
        pred_count = float(pred.sum().item())
        e = pred_count - gt_count
        abs_errs.append(abs(e))
        sq_errs.append(e * e)
    n = max(len(abs_errs), 1)
    return {"mae": sum(abs_errs) / n, "rmse": (sum(sq_errs) / n) ** 0.5}


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--save-dir", default="./checkpoints_csrnetpp")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--backbone-lr", type=float, default=1e-5)
    ap.add_argument("--new-layers-lr", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=5e-4)
    ap.add_argument("--warmup-epochs", type=int, default=5)
    ap.add_argument("--num-crops", type=int, default=9)
    ap.add_argument("--crop-size", type=int, default=512)
    ap.add_argument("--downsample", type=int, default=8)
    ap.add_argument("--density-mode", choices=["adaptive", "fixed"], default="adaptive")
    ap.add_argument("--scale-min", type=float, default=0.8)
    ap.add_argument("--scale-max", type=float, default=1.2)
    ap.add_argument("--mse-scale", type=float, default=1000.0)
    ap.add_argument("--ssim-weight", type=float, default=0.1)
    ap.add_argument("--count-weight", type=float, default=0.05,
                    help="Weight on the count loss term (raised from 0.01).")
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--val-every", type=int, default=5)
    ap.add_argument("--save-every", type=int, default=10)
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--resume", default=None)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        print("WARNING: no CUDA — training will be slow.")
    os.makedirs(args.save_dir, exist_ok=True)

    print(f"=== CSRNet++ v2 training ===")
    print(f"  Backbone LR    : {args.backbone_lr}")
    print(f"  New layers LR  : {args.new_layers_lr}")
    print(f"  Scale range    : {args.scale_min} – {args.scale_max}")
    print(f"  SSIM weight    : {args.ssim_weight} (per-image normalized)")
    print(f"  Count weight   : {args.count_weight}")
    print(f"  Grad clip      : {args.grad_clip}")
    print(f"  Save dir       : {args.save_dir}")
    print(f"  pytorch_msssim available: {HAVE_MSSSIM}")

    # Dataloaders
    train_loader = build_dataloader(
        args.data_root, "train",
        batch_size=args.batch_size, num_workers=args.num_workers,
        crop_size=args.crop_size, downsample_ratio=args.downsample,
        density_mode=args.density_mode, num_crops=args.num_crops,
        scale_range=(args.scale_min, args.scale_max),
    )
    val_loader = build_dataloader(
        args.data_root, "valid",
        batch_size=1, num_workers=args.num_workers,
        crop_size=args.crop_size, downsample_ratio=args.downsample,
        density_mode=args.density_mode,
    )
    print(f"Train items: {len(train_loader.dataset)}")
    print(f"Val items  : {len(val_loader.dataset)}")

    # Model
    model = CSRNetPP(pretrained=not args.no_pretrained).to(device)
    total = sum(p.numel() for p in model.parameters()) / 1e6
    new_params = (sum(p.numel() for p in model.cbam.parameters()) +
                  sum(p.numel() for p in model.multi_scale.parameters()) +
                  sum(p.numel() for p in model.output_head.parameters())) / 1e6
    print(f"CSRNet++ total params: {total:.2f} M  (new: {new_params:.2f} M)")

    # Loss
    loss_fn = CombinedLoss(scale=args.mse_scale,
                           ssim_weight=args.ssim_weight,
                           count_weight=args.count_weight)

    # Two-LR-group optimizer
    param_groups = get_param_groups(
        model, backbone_lr=args.backbone_lr,
        new_layers_lr=args.new_layers_lr,
        weight_decay=args.weight_decay,
    )
    optimizer = Adam(param_groups)

    warmup = LinearLR(optimizer, start_factor=0.1, end_factor=1.0,
                      total_iters=args.warmup_epochs)
    cosine = CosineAnnealingLR(optimizer,
                               T_max=args.epochs - args.warmup_epochs,
                               eta_min=1e-6)
    scheduler = SequentialLR(optimizer, schedulers=[warmup, cosine],
                             milestones=[args.warmup_epochs])

    start_epoch = 1
    best_mae = float("inf")

    if args.resume and os.path.isfile(args.resume):
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        start_epoch = ckpt["epoch"] + 1
        best_mae = ckpt.get("best_mae", best_mae)
        print(f"Resumed from {args.resume} at epoch {start_epoch}, best MAE {best_mae:.2f}")

    for epoch in range(start_epoch, args.epochs + 1):
        train_loss = train_one_epoch(model, train_loader, loss_fn,
                                     optimizer, device, epoch,
                                     grad_clip=args.grad_clip)
        scheduler.step()
        backbone_lr = optimizer.param_groups[0]["lr"]
        new_lr = optimizer.param_groups[2]["lr"]
        print(f"[epoch {epoch:3d}] train loss={train_loss:.4f}  "
              f"backbone_lr={backbone_lr:.2e}  new_lr={new_lr:.2e}")

        if epoch % args.val_every == 0 or epoch == args.epochs:
            metrics = validate(model, val_loader, device)
            print(f"[epoch {epoch:3d}]  VAL  MAE={metrics['mae']:.2f}  "
                  f"RMSE={metrics['rmse']:.2f}")

            is_best = metrics["mae"] < best_mae
            if is_best:
                best_mae = metrics["mae"]
                torch.save({
                    "epoch": epoch, "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "best_mae": best_mae, "val_metrics": metrics,
                    "args": vars(args),
                }, Path(args.save_dir) / "best.pt")
                print(f"  BEST -> {args.save_dir}/best.pt  (MAE={best_mae:.2f})")

        if epoch % args.save_every == 0:
            torch.save({
                "epoch": epoch, "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "best_mae": best_mae, "args": vars(args),
            }, Path(args.save_dir) / f"epoch_{epoch:03d}.pt")


if __name__ == "__main__":
    main()
