from __future__ import annotations

import platform
import sys

import numpy as np
import torch
import torchvision


def env_info() -> dict:
    """Versions and hardware, saved with every run."""
    info = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "numpy": np.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version() if torch.cuda.is_available() else None,
    }
    if torch.cuda.is_available():
        info["gpu"] = torch.cuda.get_device_name(0)
    try:
        import pytorch_msssim  # noqa: F401
        info["pytorch_msssim"] = True
    except ImportError:
        info["pytorch_msssim"] = False
    return info
