#!/usr/bin/env bash
# One-time setup on the GPU machine (Linux or WSL2, NVIDIA driver installed).
#   bash scripts/setup_gpu.sh            # CSRNet models only
#   bash scripts/setup_gpu.sh --mamba    # also MambaVision-Count (needs the CUDA toolkit / nvcc)
#
# The default CUDA 12.8 build runs on RTX 20 to RTX 50 cards (RTX 50 needs
# 12.8 or newer). For another build:  CUDA_TAG=cu126 bash scripts/setup_gpu.sh
set -euo pipefail
cd "$(dirname "$0")/.."
CUDA_TAG=${CUDA_TAG:-cu128}

[[ -d .venv ]] || python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip wheel "setuptools<81" packaging ninja
pip install torch==2.9.1 torchvision==0.24.1 --index-url "https://download.pytorch.org/whl/$CUDA_TAG"
pip install -r requirements.txt

python - <<'PY'
import torch
print("torch", torch.__version__, "| CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
    # fails here if this PyTorch build has no kernels for the card
    x = torch.randn(2, 3, 64, 64, device="cuda")
    torch.nn.Conv2d(3, 8, 3).cuda()(x).sum().backward()
    print("GPU convolution: OK")
PY

if [[ "${1:-}" == "--mamba" ]]; then
  # nvcc must have the same major.minor version as the PyTorch build
  cuda_version=$(python -c "import torch; print(torch.version.cuda)")
  if [[ -z "${CUDA_HOME:-}" && -d "/usr/local/cuda-$cuda_version" ]]; then
    export CUDA_HOME="/usr/local/cuda-$cuda_version"
  fi
  [[ -n "${CUDA_HOME:-}" ]] && export PATH="$CUDA_HOME/bin:$PATH"
  command -v nvcc >/dev/null || { echo "nvcc not found: install CUDA toolkit $cuda_version"; exit 1; }
  # mamba-ssm does not import with newer transformers releases
  pip install einops timm==1.0.15 transformers==4.50.0
  # 2.2.6 is the first release whose kernels are built for RTX 50 cards
  MAX_JOBS=${MAX_JOBS:-4} MAMBA_FORCE_BUILD=TRUE \
    pip install mamba-ssm==2.2.6.post3 --no-build-isolation --no-cache-dir
  pip install mambavision==1.2.0 --no-deps
  python - <<'PY'
# compare the CUDA scan with the reference version, so that a broken build is
# reported here instead of training silently with the slow fallback
import torch
from mamba_ssm.ops.selective_scan_interface import selective_scan_fn
from crowdcount.models.selective_scan import selective_scan_ref
torch.manual_seed(0)
b, d, n, l = 2, 8, 4, 32
u, delta = torch.randn(b, d, l).cuda(), torch.rand(b, d, l).cuda()
A, B, C = -torch.rand(d, n).cuda(), torch.randn(b, n, l).cuda(), torch.randn(b, n, l).cuda()
D = torch.ones(d).cuda()
gap = (selective_scan_fn(u, delta, A, B, C, D) - selective_scan_ref(u, delta, A, B, C, D)).abs().max()
assert gap < 1e-3, f"CUDA scan differs from the reference by {gap}"
print(f"mamba-ssm CUDA scan: OK (max difference {gap:.1e})")
PY
fi

python scripts/count_params.py
python -m pytest -q tests
echo "Setup done. Activate with: source .venv/bin/activate"
