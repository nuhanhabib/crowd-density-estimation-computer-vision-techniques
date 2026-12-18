"""Model registry and dual learning-rate parameter groups."""

from __future__ import annotations

import torch.nn as nn

from .csrnet import CSRNet
from .csrnetpp import CSRNetPP
from .hybrid_csrnet import HybridCSRNet

def _mambavision_count(**kwargs):
    from .mambavision_count import MambaVisionCount  # needs the mambavision package
    return MambaVisionCount(**kwargs)


MODELS = {
    "csrnet": CSRNet,
    "hybrid_csrnet": HybridCSRNet,
    "csrnetpp": CSRNetPP,
    "mambavision_count": _mambavision_count,
}


def build_model(name: str, **kwargs) -> nn.Module:
    try:
        factory = MODELS[name.lower()]
    except KeyError:
        raise ValueError(f"unknown model {name!r}; choose from {list(MODELS)}")
    return factory(**kwargs)


def get_param_groups(model: nn.Module, backbone_lr: float, new_layers_lr: float,
                     weight_decay: float = 5e-4):
    """Backbone (pre-trained VGG front-end + CSRNet back-end) at a small LR,
    newly added modules at a larger LR (thesis Sec 4.10)."""
    groups = []
    for m in model.backbone_modules():
        groups.append({"params": list(m.parameters()), "lr": backbone_lr,
                       "weight_decay": weight_decay, "name": "backbone"})
    for m in model.new_modules():
        params = list(m.parameters())
        if params:
            groups.append({"params": params, "lr": new_layers_lr,
                           "weight_decay": weight_decay, "name": "new"})
    return groups


def count_parameters(model: nn.Module) -> dict:
    total = sum(p.numel() for p in model.parameters())
    backbone = sum(p.numel() for m in model.backbone_modules() for p in m.parameters())
    return {"total": total, "backbone": backbone, "new": total - backbone}


__all__ = ["CSRNet", "HybridCSRNet", "CSRNetPP", "build_model",
           "get_param_groups", "count_parameters", "MODELS"]
