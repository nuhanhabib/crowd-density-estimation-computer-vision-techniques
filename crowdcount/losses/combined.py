"""Training losses.

CombinedLoss (CSRNet++, Eq 4.7), ported from the original train_csrnetpp.py:
    L = scale * ( L1(pred, gt) + ssim_w * (1 - SSIM(pred_n, gt_n)) )
        + count_w * mean_b |sum(pred_b) - sum(gt_b)|
SSIM is computed on each (pred, gt) pair divided by their joint maximum.
Final thesis run: scale 1000, ssim_w 0, count_w 0.001.

DensityCountLoss (baseline / Hybrid CSRNet, Eq 4.4 / 4.5):
    L = scale * MSE(pred, gt) + count_w * mean_b |sum(pred_b) - sum(gt_b)|
Baseline: count_w 0 [A-04]; Hybrid: count_w 0.01, scale 1000 [A-09].
"""

from __future__ import annotations

import inspect

import torch
import torch.nn as nn
import torch.nn.functional as F

from .ssim import ssim


def _count_loss(pred, target):
    return (pred.sum(dim=(1, 2, 3)) - target.sum(dim=(1, 2, 3))).abs().mean()


class CombinedLoss(nn.Module):
    def __init__(self, scale: float = 1000.0, ssim_weight: float = 0.1,
                 count_weight: float = 0.05):
        super().__init__()
        self.scale = scale
        self.ssim_weight = ssim_weight
        self.count_weight = count_weight

    @staticmethod
    def normalized_ssim(pred, target):
        vals = []
        for b in range(pred.size(0)):
            p, t = pred[b:b + 1], target[b:b + 1]
            m = torch.max(p.max(), t.max()).clamp(min=1e-6)
            vals.append(ssim(p / m, t / m, data_range=1.0))
        return torch.stack(vals).mean()

    def forward(self, pred, target):
        l1 = F.l1_loss(pred, target)
        if self.ssim_weight:
            ssim_val = self.normalized_ssim(pred, target)
        else:  # skip the per-image SSIM when its weight is zero (same total)
            ssim_val = pred.new_tensor(1.0)
        ssim_loss = 1.0 - ssim_val
        count = _count_loss(pred, target)
        total = self.scale * (l1 + self.ssim_weight * ssim_loss) + self.count_weight * count
        parts = {"l1": l1.item(), "count": count.item()}
        if self.ssim_weight:
            parts["ssim"] = ssim_val.item()
        return total, parts


class DensityCountLoss(nn.Module):
    def __init__(self, scale: float = 1000.0, count_weight: float = 0.0):
        super().__init__()
        self.scale = scale
        self.count_weight = count_weight

    def forward(self, pred, target):
        mse = F.mse_loss(pred, target)
        count = _count_loss(pred, target)
        total = self.scale * mse + self.count_weight * count
        return total, {"mse": mse.item(), "count": count.item()}


LOSSES = {"combined": CombinedLoss, "mse": DensityCountLoss}


def build_loss(name: str, **kwargs) -> nn.Module:
    """Build a loss; keys the loss does not take (e.g. ``ssim_weight`` for the
    MSE loss, inherited from a base config) must be zero / unset."""
    try:
        cls = LOSSES[name.lower()]
    except KeyError:
        raise ValueError(f"unknown loss {name!r}; choose from {list(LOSSES)}")
    accepted = inspect.signature(cls.__init__).parameters
    extra = {k: v for k, v in kwargs.items() if k not in accepted}
    bad = {k: v for k, v in extra.items() if v}
    if bad:
        raise ValueError(f"loss {name!r} does not use {bad}")
    return cls(**{k: v for k, v in kwargs.items() if k in accepted})
