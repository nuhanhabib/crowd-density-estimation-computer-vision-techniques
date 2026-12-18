"""Plain PyTorch selective scan (the S6 recurrence used by Mamba).

MambaVision calls ``mamba_ssm.ops.selective_scan_interface.selective_scan_fn``,
a fused CUDA kernel. When ``mamba_ssm`` is not installed (CPU machines,
tests), this reference implementation is used instead. It gives the same
result but is much slower, so real training should use the CUDA kernel.
"""

from __future__ import annotations

import sys
import types
import warnings

import torch
import torch.nn.functional as F


def selective_scan_ref(u, delta, A, B, C, D=None, z=None, delta_bias=None,
                       delta_softplus=False, return_last_state=False):
    """u, delta: (b, d, l); A: (d, n); B, C: (b, n, l); D: (d,); z: (b, d, l)."""
    dtype_in = u.dtype
    u, delta = u.float(), delta.float()
    if delta_bias is not None:
        delta = delta + delta_bias[..., None].float()
    if delta_softplus:
        delta = F.softplus(delta)
    b, d, length = u.shape
    A, B, C = A.float(), B.float(), C.float()
    deltaA = torch.exp(torch.einsum("bdl,dn->bdln", delta, A))
    deltaB_u = torch.einsum("bdl,bnl,bdl->bdln", delta, B, u)
    x = u.new_zeros((b, d, A.shape[1]))
    ys = []
    for i in range(length):
        x = deltaA[:, :, i] * x + deltaB_u[:, :, i]
        ys.append(torch.einsum("bdn,bn->bd", x, C[:, :, i]))
    y = torch.stack(ys, dim=2)
    if D is not None:
        y = y + u * D.float()[:, None]
    if z is not None:
        y = y * F.silu(z.float())
    y = y.to(dtype_in)
    return (y, x) if return_last_state else y


def ensure_selective_scan() -> bool:
    """Make ``mamba_ssm.ops.selective_scan_interface`` importable.

    Returns True when the real CUDA kernel is available, False when the
    reference implementation was installed in its place.
    """
    try:
        import mamba_ssm.ops.selective_scan_interface  # noqa: F401
        return True
    except Exception:
        pass
    warnings.warn("mamba_ssm is not available; MambaVision uses the slow PyTorch "
                  "selective scan. Install mamba-ssm on the GPU machine for training.")
    pkg = types.ModuleType("mamba_ssm")
    ops = types.ModuleType("mamba_ssm.ops")
    ssi = types.ModuleType("mamba_ssm.ops.selective_scan_interface")
    ssi.selective_scan_fn = selective_scan_ref
    pkg.ops, ops.selective_scan_interface = ops, ssi
    sys.modules.setdefault("mamba_ssm", pkg)
    sys.modules.setdefault("mamba_ssm.ops", ops)
    sys.modules.setdefault("mamba_ssm.ops.selective_scan_interface", ssi)
    return False
