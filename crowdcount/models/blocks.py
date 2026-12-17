"""Shared building blocks: VGG-16 front-end, dilated back-end, CBAM and
multi-scale fusion (ported unchanged from the original model_csrnetpp.py)."""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn
from torchvision import models


def vgg16_frontend(pretrained: bool = True) -> nn.Sequential:
    """First 10 conv layers of VGG-16 (features[:23]), output stride 8, 512 ch."""
    weights = models.VGG16_Weights.IMAGENET1K_V1 if pretrained else None
    try:
        vgg = models.vgg16(weights=weights)
    except Exception as e:  # e.g. no internet to fetch the weights
        raise RuntimeError(
            "Could not load the ImageNet VGG-16 weights. Training from random "
            "weights would not reproduce the thesis, so this is an error. Check "
            "the internet connection (the weights are downloaded once to "
            "~/.cache/torch), or set model.pretrained=false for a quick test."
        ) from e
    return nn.Sequential(*list(vgg.features.children())[:23])


def dilated_backend(in_channels: int = 512,
                    channels: Sequence[int] = (512, 512, 512, 256, 128, 64),
                    dilation: int = 2) -> nn.Sequential:
    """CSRNet back-end: 3x3 convs with the given dilation, each followed by ReLU."""
    layers, c = [], in_channels
    for out in channels:
        layers += [nn.Conv2d(c, out, 3, padding=dilation, dilation=dilation),
                   nn.ReLU(inplace=True)]
        c = out
    return nn.Sequential(*layers)


def init_normal(module: nn.Module, std: float = 0.01):
    """N(0, std) conv weights, zero bias, BN weight 1 / bias 0 (original CSRNet init)."""
    for m in module.modules():
        if isinstance(m, nn.Conv2d):
            nn.init.normal_(m.weight, std=std)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.BatchNorm2d):
            nn.init.constant_(m.weight, 1)
            nn.init.constant_(m.bias, 0)


class ChannelAttention(nn.Module):
    def __init__(self, in_channels: int, reduction: int = 16):
        super().__init__()
        hidden = max(in_channels // reduction, 4)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.mlp = nn.Sequential(
            nn.Conv2d(in_channels, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, in_channels, kernel_size=1, bias=False),
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        scale = self.sigmoid(self.mlp(self.avg_pool(x)) + self.mlp(self.max_pool(x)))
        return x * scale


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size: int = 7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size,
                              padding=(kernel_size - 1) // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg = torch.mean(x, dim=1, keepdim=True)
        mx, _ = torch.max(x, dim=1, keepdim=True)
        return x * self.sigmoid(self.conv(torch.cat([avg, mx], dim=1)))


class CBAM(nn.Module):
    """Channel attention followed by spatial attention (Woo et al., 2018)."""

    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        self.ca = ChannelAttention(channels, reduction)
        self.sa = SpatialAttention()

    def forward(self, x):
        return self.sa(self.ca(x))


class MultiScaleFusion(nn.Module):
    """1x1 / 3x3 / 5x5 branches (C -> C/2, BN, ReLU) -> concat -> 1x1 -> C (BN, ReLU)."""

    def __init__(self, in_channels: int):
        super().__init__()
        b = in_channels // 2

        def branch(k):
            return nn.Sequential(
                nn.Conv2d(in_channels, b, kernel_size=k, padding=k // 2, bias=False),
                nn.BatchNorm2d(b), nn.ReLU(inplace=True))

        self.branch1, self.branch3, self.branch5 = branch(1), branch(3), branch(5)
        self.fuse = nn.Sequential(
            nn.Conv2d(b * 3, in_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(in_channels), nn.ReLU(inplace=True))

    def forward(self, x):
        return self.fuse(torch.cat([self.branch1(x), self.branch3(x), self.branch5(x)], 1))
