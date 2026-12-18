"""SSIM used inside the training loss (same as the original train_csrnetpp.py:
pytorch_msssim when installed [ASSUMPTION A-02], otherwise a manual
11x11 Gaussian-window SSIM)."""

from __future__ import annotations

import torch
import torch.nn.functional as F

try:
    from pytorch_msssim import ssim as _pms_ssim
    HAVE_MSSSIM = True
except ImportError:  # pragma: no cover
    HAVE_MSSSIM = False


def manual_ssim(pred: torch.Tensor, target: torch.Tensor,
                window_size: int = 11, data_range: float = 1.0) -> torch.Tensor:
    device, dtype = pred.device, pred.dtype
    coords = torch.arange(window_size, dtype=dtype, device=device) - window_size // 2
    g = torch.exp(-(coords ** 2) / (2 * 1.5 ** 2))
    g = (g / g.sum()).view(1, 1, 1, -1)
    win = (g.transpose(2, 3) * g)
    C = pred.size(1)
    win = win.expand(C, 1, window_size, window_size)
    pad = window_size // 2
    mu_p = F.conv2d(pred, win, padding=pad, groups=C)
    mu_t = F.conv2d(target, win, padding=pad, groups=C)
    sig_p = F.conv2d(pred * pred, win, padding=pad, groups=C) - mu_p * mu_p
    sig_t = F.conv2d(target * target, win, padding=pad, groups=C) - mu_t * mu_t
    sig_pt = F.conv2d(pred * target, win, padding=pad, groups=C) - mu_p * mu_t
    C1, C2 = (0.01 * data_range) ** 2, (0.03 * data_range) ** 2
    num = (2 * mu_p * mu_t + C1) * (2 * sig_pt + C2)
    den = (mu_p * mu_p + mu_t * mu_t + C1) * (sig_p + sig_t + C2)
    return (num / den).mean()


def ssim(pred: torch.Tensor, target: torch.Tensor, data_range: float = 1.0) -> torch.Tensor:
    if HAVE_MSSSIM:
        return _pms_ssim(pred, target, data_range=data_range)
    return manual_ssim(pred, target, data_range=data_range)
