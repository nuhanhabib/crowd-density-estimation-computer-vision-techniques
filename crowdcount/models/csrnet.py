"""Baseline CSRNet (Li et al., 2018), thesis Sec 4.5.

VGG-16 front-end (10 conv) -> 6 dilated convs (dilation 2) -> 1x1 conv.
[ASSUMPTION A-05] Output head initialised N(0, 0.01), no output ReLU, as in
the original CSRNet.
"""

from __future__ import annotations

import torch.nn as nn

from .blocks import dilated_backend, init_normal, vgg16_frontend


class CSRNet(nn.Module):
    def __init__(self, pretrained: bool = True, output_relu: bool = False):
        super().__init__()
        self.frontend = vgg16_frontend(pretrained)
        self.backend = dilated_backend()
        self.output_layer = nn.Conv2d(64, 1, kernel_size=1)
        self.output_relu = output_relu
        init_normal(self.backend)
        init_normal(self.output_layer)

    def forward(self, x):
        x = self.output_layer(self.backend(self.frontend(x)))
        return x.relu() if self.output_relu else x

    def backbone_modules(self):
        return [self.frontend, self.backend]

    def new_modules(self):
        return [self.output_layer]
