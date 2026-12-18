"""MambaVision-Count, the comparison model of thesis Sec 4.9.

The thesis gives "MambaVision backbone with a dual-branch head that jointly
predicts a density map and a scalar count" and nothing more, so:

[ASSUMPTION A-11] Backbone: MambaVision-T with ImageNet-1K weights (NVlabs,
  ``mambavision`` package; weights downloaded from Hugging Face).
[ASSUMPTION A-12] Head:
  * density branch: features after stages 1, 2 and 4 (strides 8, 16, 32)
    -> 1x1 lateral convs to 128 ch -> top-down upsample-and-add (FPN style)
    -> 3x3 conv, BN, ReLU -> 3x3 conv 128->64, ReLU -> 1x1 conv (linear
    output, as in the original CSRNet; a final ReLU here stopped learning in
    the overfit check because the sparse L1 target pushed every output
    below zero within a few steps), giving a stride-8 map like the CSRNet
    models;
  * count branch: global average pool of the last stage -> MLP 640-256-1,
    predicting log(1 + count).
  In training the model returns (density, log_count) and the loss adds
  ``count_head_weight * |log_count - log(1 + true count)|``. In evaluation it
  returns the density map only, and the count is its sum, as for every
  other model, so all models are evaluated identically.
"""

from __future__ import annotations

import argparse
import contextlib
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from .blocks import init_normal
from .selective_scan import ensure_selective_scan

WEIGHTS_DIR = Path.home() / ".cache" / "crowdcount"


def _allow_checkpoint_args():
    """The released weights file also stores its training arguments (an
    ``argparse.Namespace``), which PyTorch 2.6+ refuses to load by default.
    Allow only that type, so the safe ``weights_only`` loading stays on."""
    safe_globals = getattr(torch.serialization, "safe_globals", None)
    return safe_globals([argparse.Namespace]) if safe_globals else contextlib.nullcontext()


def _build_backbone(variant: str, pretrained: bool):
    ensure_selective_scan()
    from mambavision.models import mamba_vision as mv  # imported lazily

    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    try:
        with _allow_checkpoint_args():
            net = getattr(mv, variant)(pretrained=pretrained,
                                       model_path=str(WEIGHTS_DIR / f"{variant}.pth.tar"))
    except Exception as e:
        if pretrained:
            raise RuntimeError(f"Could not load ImageNet weights for {variant} ({e}). "
                               "Check the internet connection, or set "
                               "model.pretrained=false for a quick test.") from e
        raise
    net.head = nn.Identity()
    return net


class MambaVisionCount(nn.Module):
    def __init__(self, pretrained: bool = True, variant: str = "mamba_vision_T",
                 decoder_channels: int = 128):
        super().__init__()
        self.backbone = _build_backbone(variant, pretrained)
        dim = self.backbone.levels[0].blocks[0].conv1.in_channels
        dims = [dim * 2, dim * 4, dim * 8]  # strides 8, 16, 32 (after stages 1, 2, 4)
        c = decoder_channels
        self.lateral = nn.ModuleList([nn.Conv2d(d, c, 1) for d in dims])
        self.smooth = nn.Sequential(nn.Conv2d(c, c, 3, padding=1, bias=False),
                                    nn.BatchNorm2d(c), nn.ReLU(inplace=True))
        self.density_head = nn.Sequential(nn.Conv2d(c, 64, 3, padding=1), nn.ReLU(inplace=True),
                                          nn.Conv2d(64, 1, 1))
        self.count_head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                                        nn.Linear(dims[-1], 256), nn.ReLU(inplace=True),
                                        nn.Linear(256, 1))
        init_normal(self.lateral)
        init_normal(self.smooth)
        init_normal(self.density_head)

    def _features(self, x):
        b = self.backbone
        x = b.patch_embed(x)
        feats = []
        for level in b.levels:
            x = level(x)
            feats.append(x)
        # stage outputs: [s8, s16, s32, s32 (last stage, no downsample)]
        return feats[0], feats[1], feats[3]

    def forward(self, x):
        H, W = x.shape[-2:]
        ph, pw = (-H) % 32, (-W) % 32  # backbone needs multiples of 32
        if ph or pw:
            x = F.pad(x, (0, pw, 0, ph))
        f8, f16, f32 = self._features(x)
        p = self.lateral[2](f32)
        p = self.lateral[1](f16) + F.interpolate(p, size=f16.shape[-2:], mode="bilinear",
                                                 align_corners=False)
        p = self.lateral[0](f8) + F.interpolate(p, size=f8.shape[-2:], mode="bilinear",
                                                align_corners=False)
        density = self.density_head(self.smooth(p))
        density = density[..., : H // 8, : W // 8]
        if self.training:
            return density, self.count_head(f32).squeeze(1)
        return density

    def backbone_modules(self):
        return [self.backbone]

    def new_modules(self):
        return [self.lateral, self.smooth, self.density_head, self.count_head]
