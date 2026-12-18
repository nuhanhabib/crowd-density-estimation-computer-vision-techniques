"""First Hybrid CSRNet, thesis Sec 4.7 (the rejected design).

VGG-16 front-end -> CBAM on the 512-channel front-end output -> three
parallel dilated back-end branches (dilation 1, 2, 3) -> concat -> 1x1 fuse
to 64 channels -> 1x1 output conv. No residual connection and no BatchNorm
in the new layers (Table 4.3).

[ASSUMPTION A-07] The branch widths are not recorded. Each branch uses
512 -> 256 -> 128 -> 64 (dilation d), which gives about 19.4M parameters in
total, i.e. about +3.2M over the baseline; the thesis reports "approximately
20 million (approximately four million more than the baseline)". The widths
are a constructor argument so they can be changed once confirmed.
"""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn

from .blocks import CBAM, dilated_backend, init_normal, vgg16_frontend


class HybridCSRNet(nn.Module):
    def __init__(self, pretrained: bool = True,
                 dilations: Sequence[int] = (1, 2, 3),
                 branch_channels: Sequence[int] = (512, 256, 128, 64),
                 output_relu: bool = False):
        super().__init__()
        self.frontend = vgg16_frontend(pretrained)
        self.cbam = CBAM(512, reduction=16)
        self.branches = nn.ModuleList(
            [dilated_backend(512, branch_channels, d) for d in dilations])
        c = branch_channels[-1]
        self.fuse = nn.Sequential(nn.Conv2d(c * len(dilations), 64, kernel_size=1),
                                  nn.ReLU(inplace=True))
        self.output_layer = nn.Conv2d(64, 1, kernel_size=1)
        self.output_relu = output_relu
        for m in (self.cbam, self.branches, self.fuse, self.output_layer):
            init_normal(m)

    def forward(self, x):
        x = self.cbam(self.frontend(x))
        x = self.fuse(torch.cat([b(x) for b in self.branches], dim=1))
        x = self.output_layer(x)
        return x.relu() if self.output_relu else x

    def backbone_modules(self):
        return [self.frontend]

    def new_modules(self):
        return [self.cbam, self.branches, self.fuse, self.output_layer]
