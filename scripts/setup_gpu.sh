#!/usr/bin/env bash
# One-time setup on the GPU machine (Linux, NVIDIA driver installed).
#   bash scripts/setup_gpu.sh            # CSRNet models only
#   bash scripts/setup_gpu.sh --mamba    # also MambaVision-Count (needs the CUDA toolkit / nvcc)
set -euo pipefail
cd "$(dirname "$0")/.."

python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip wheel
# CUDA 12.x build of PyTorch; change cu121 to match `nvidia-smi` if needed
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt

if [[ "${1:-}" == "--mamba" ]]; then
  pip install einops timm
  pip install mamba-ssm --no-build-isolation
  pip install mambavision --no-deps
fi

python - <<'PY'
import torch
print("torch", torch.__version__, "| CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
PY
python scripts/count_params.py
python -m pytest -q tests
echo "Setup done. Activate with: source .venv/bin/activate"
