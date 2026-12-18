"""CSRNet++ (proposed model), thesis Sec 4.8. Ported unchanged from the
original model_csrnetpp.py: state-dict keys are identical, so checkpoints of
the original code load directly.

VGG-16 front-end -> CSRNet dilated back-end (64 ch)
-> out = x + MSF(CBAM(x)) -> 3x3 conv 64->32, ReLU, 1x1 conv 32->1 -> ReLU
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .blocks import CBAM, MultiScaleFusion, dilated_backend, init_normal, vgg16_frontend


class CSRNetPP(nn.Module):
    def __init__(self, pretrained: bool = True, use_cbam: bool = True,
                 use_msf: bool = True, use_residual: bool = True):
        super().__init__()
        self.frontend = vgg16_frontend(pretrained)
        self.backend = dilated_backend()
        self.cbam = CBAM(channels=64, reduction=16) if use_cbam else nn.Identity()
        self.multi_scale = MultiScaleFusion(in_channels=64) if use_msf else nn.Identity()
        self.use_residual = use_residual
        self.output_head = nn.Sequential(
            nn.Conv2d(64, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 1, kernel_size=1),
        )
        for m in (self.cbam, self.multi_scale, self.output_head):
            init_normal(m)

    def forward(self, x):
        x = self.backend(self.frontend(x))
        refined = self.multi_scale(self.cbam(x))
        x = x + refined if self.use_residual else refined
        return torch.relu(self.output_head(x))

    def backbone_modules(self):
        return [self.frontend, self.backend]

    def new_modules(self):
        return [self.cbam, self.multi_scale, self.output_head]
