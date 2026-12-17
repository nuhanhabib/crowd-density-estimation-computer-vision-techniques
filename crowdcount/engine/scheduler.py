from __future__ import annotations

from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR


def build_scheduler(optimizer, epochs: int, warmup_epochs: int = 5,
                    warmup_start_factor: float = 0.1, min_lr: float = 1e-6):
    """Linear warm-up for ``warmup_epochs`` then cosine decay to ``min_lr``,
    stepped once per epoch (same as the original training script)."""
    if warmup_epochs <= 0:
        return CosineAnnealingLR(optimizer, T_max=max(1, epochs), eta_min=min_lr)
    warmup = LinearLR(optimizer, start_factor=warmup_start_factor, end_factor=1.0,
                      total_iters=warmup_epochs)
    cosine = CosineAnnealingLR(optimizer, T_max=max(1, epochs - warmup_epochs),
                               eta_min=min_lr)
    return SequentialLR(optimizer, schedulers=[warmup, cosine],
                        milestones=[warmup_epochs])
