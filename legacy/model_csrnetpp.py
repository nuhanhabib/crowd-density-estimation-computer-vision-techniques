"""
model_csrnetpp.py — CSRNet++ v2: CSRNet with safe targeted enhancements.

Changes vs v1:
  + Residual connection around CBAM + Multi-Scale Fusion
    (helps gradient flow, lets the model fall back to backbone features)
  + BatchNorm2d in Multi-Scale Fusion branches (training stability)

Structure:
    Image -> VGG-16 frontend -> Dilated backend -> [+CBAM+MSF -> +residual] -> Head -> Density
            ^------- KEPT INTACT -------^         ^----------- NEW ------------^
"""

from __future__ import annotations
import torch
import torch.nn as nn
from torchvision import models


# ----------------------------------------------------------------------
# CBAM Attention
# ----------------------------------------------------------------------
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
        avg = self.mlp(self.avg_pool(x))
        mx = self.mlp(self.max_pool(x))
        scale = self.sigmoid(avg + mx)
        return x * scale


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size: int = 7):
        super().__init__()
        pad = (kernel_size - 1) // 2
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size, padding=pad, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg = torch.mean(x, dim=1, keepdim=True)
        mx, _ = torch.max(x, dim=1, keepdim=True)
        attn = torch.cat([avg, mx], dim=1)
        attn = self.sigmoid(self.conv(attn))
        return x * attn


class CBAM(nn.Module):
    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        self.ca = ChannelAttention(channels, reduction)
        self.sa = SpatialAttention()

    def forward(self, x):
        x = self.ca(x)
        x = self.sa(x)
        return x


# ----------------------------------------------------------------------
# Multi-Scale Fusion (with BatchNorm for stability)
# ----------------------------------------------------------------------
class MultiScaleFusion(nn.Module):
    """1x1, 3x3, 5x5 parallel branches with BN+ReLU -> concat -> 1x1 fuse with BN+ReLU.

    BatchNorm helps with:
      - Internal covariate shift across branches
      - Stable training with multi-scale features that have different magnitudes
    """
    def __init__(self, in_channels: int):
        super().__init__()
        branch_ch = in_channels // 2

        self.branch1 = nn.Sequential(
            nn.Conv2d(in_channels, branch_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(branch_ch),
            nn.ReLU(inplace=True),
        )
        self.branch3 = nn.Sequential(
            nn.Conv2d(in_channels, branch_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(branch_ch),
            nn.ReLU(inplace=True),
        )
        self.branch5 = nn.Sequential(
            nn.Conv2d(in_channels, branch_ch, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm2d(branch_ch),
            nn.ReLU(inplace=True),
        )
        self.fuse = nn.Sequential(
            nn.Conv2d(branch_ch * 3, in_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        b1 = self.branch1(x)
        b3 = self.branch3(x)
        b5 = self.branch5(x)
        out = torch.cat([b1, b3, b5], dim=1)
        return self.fuse(out)


# ----------------------------------------------------------------------
# CSRNet++ full model
# ----------------------------------------------------------------------
class CSRNetPP(nn.Module):
    def __init__(self, pretrained: bool = True):
        super().__init__()

        # Frontend: VGG-16 first 10 conv layers (stride 8)
        try:
            vgg = (models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1)
                   if pretrained else models.vgg16(weights=None))
        except Exception:
            vgg = models.vgg16(pretrained=pretrained)
        self.frontend = nn.Sequential(*list(vgg.features.children())[:23])

        # Backend: dilated convs (same as baseline CSRNet)
        self.backend = nn.Sequential(
            nn.Conv2d(512, 512, 3, padding=2, dilation=2), nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, 3, padding=2, dilation=2), nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, 3, padding=2, dilation=2), nn.ReLU(inplace=True),
            nn.Conv2d(512, 256, 3, padding=2, dilation=2), nn.ReLU(inplace=True),
            nn.Conv2d(256, 128, 3, padding=2, dilation=2), nn.ReLU(inplace=True),
            nn.Conv2d(128,  64, 3, padding=2, dilation=2), nn.ReLU(inplace=True),
        )

        # NEW refinement modules
        self.cbam = CBAM(channels=64, reduction=16)
        self.multi_scale = MultiScaleFusion(in_channels=64)

        # Improved output head: 3x3 + ReLU + 1x1
        self.output_head = nn.Sequential(
            nn.Conv2d(64, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32,  1, kernel_size=1),
        )

        self._init_new_weights()

    def _init_new_weights(self):
        for module in [self.cbam, self.multi_scale, self.output_head]:
            for m in module.modules():
                if isinstance(m, nn.Conv2d):
                    nn.init.normal_(m.weight, std=0.01)
                    if m.bias is not None:
                        nn.init.constant_(m.bias, 0)
                elif isinstance(m, nn.BatchNorm2d):
                    nn.init.constant_(m.weight, 1)
                    nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.frontend(x)              # 512 x H/8 x W/8
        x = self.backend(x)               #  64 x H/8 x W/8

        # ===== Residual block: CBAM + MSF + skip =====================
        # If the new modules ever hurt features, the residual lets the
        # network fall back to the backbone output (gradient can flow
        # around the new layers).
        residual = x
        x = self.cbam(x)
        x = self.multi_scale(x)
        x = x + residual
        # =============================================================

        x = self.output_head(x)           #  1 x H/8 x W/8
        return torch.relu(x)              # non-negative density


# ----------------------------------------------------------------------
# Parameter groups (different LR for backbone vs new layers)
# ----------------------------------------------------------------------
def get_param_groups(model: CSRNetPP, backbone_lr: float = 1e-5,
                     new_layers_lr: float = 1e-4,
                     weight_decay: float = 5e-4):
    return [
        {"params": model.frontend.parameters(),    "lr": backbone_lr,   "weight_decay": weight_decay},
        {"params": model.backend.parameters(),     "lr": backbone_lr,   "weight_decay": weight_decay},
        {"params": model.cbam.parameters(),        "lr": new_layers_lr, "weight_decay": weight_decay},
        {"params": model.multi_scale.parameters(), "lr": new_layers_lr, "weight_decay": weight_decay},
        {"params": model.output_head.parameters(), "lr": new_layers_lr, "weight_decay": weight_decay},
    ]


# ----------------------------------------------------------------------
# Smoke test
# ----------------------------------------------------------------------
if __name__ == "__main__":
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=== CSRNet++ v2 (Residual + BN) ===")
    m = CSRNetPP(pretrained=False).to(dev)
    m.eval()
    x = torch.randn(2, 3, 512, 512, device=dev)
    with torch.no_grad():
        y = m(x)
    print("input  :", tuple(x.shape))
    print("output :", tuple(y.shape))
    total = sum(p.numel() for p in m.parameters()) / 1e6
    new_params = (sum(p.numel() for p in m.cbam.parameters()) +
                  sum(p.numel() for p in m.multi_scale.parameters()) +
                  sum(p.numel() for p in m.output_head.parameters())) / 1e6
    print(f"total params : {total:.2f} M")
    print(f"NEW params   : {new_params:.2f} M")
