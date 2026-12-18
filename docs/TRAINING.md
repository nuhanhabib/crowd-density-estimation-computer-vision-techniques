# Training on the GPU machine

## 1. Setup

```bash
git clone https://github.com/nuhanhabib/crowd-density-estimation-computer-vision-techniques.git
cd crowd-density-estimation-computer-vision-techniques
python -m venv .venv && source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121   # match your CUDA
pip install -r requirements.txt
python -m pytest -q tests
```

Put the datasets under `data/` (see the README) and check them:

```bash
python scripts/check_data.py --dataset arbeitsplatz --root data/arbeitsplatz
python scripts/check_data.py --dataset jhu --root data/jhu_crowd_v2.0 --cache-dir cache/jhu
```

The first training run downloads the ImageNet VGG-16 weights (about 530 MB)
to `~/.cache/torch`. If they cannot be downloaded, training stops with an
error instead of silently starting from random weights.

## 2. Suggested order (plan Step 5)

1. Quick check that everything runs on the GPU (a few minutes):
   `python scripts/train.py configs/arbeitsplatz/csrnetpp_final.yaml --set train.epochs=1 train.max_iters_per_epoch=50`
2. Reproduce the final Arbeitsplatz CSRNet++ run (target test MAE 24.82):
   `python scripts/train.py configs/arbeitsplatz/csrnetpp_final.yaml`
   then `python scripts/eval.py --checkpoint runs/arbeitsplatz_csrnetpp_final/best.pt --split test`
3. Baseline, Hybrid and the L1+SSIM+count row: `python scripts/run_ablation.py`
4. JHU-CROWD++: `configs/jhu/csrnet_baseline.yaml`, `configs/jhu/csrnetpp.yaml`
5. MambaVision-Count (JHU): `configs/jhu/mambavision_count.yaml`. It needs two
   extra packages that build CUDA code, so install them on the GPU machine:

   ```bash
   pip install mamba-ssm --no-build-isolation   # needs the CUDA toolkit (nvcc)
   pip install mambavision --no-deps einops timm
   ```

   Without `mamba-ssm` the model still runs, using a plain PyTorch version of
   the scan that is far too slow for real training (it is what the CPU tests
   use). The training log prints a warning in that case. The MambaVision-T
   ImageNet weights are downloaded from Hugging Face on first use.

Long runs: start them inside `tmux` so they survive a closed terminal.
Interrupted runs continue with `--resume runs/<name>/last.pt`.

## 3. Outputs

Each run writes to `runs/<name>/`:

| File | Content |
|---|---|
| `config.yaml`, `env.json` | exact settings, library versions, GPU, parameter counts |
| `train.log`, `history.csv` | per-epoch loss, learning rates, validation MAE / RMSE |
| `best.pt` | checkpoint with the lowest **validation** MAE (test split never used) |
| `last.pt`, `epoch_XXX.pt` | for resuming |
| `metrics_test.json`, `per_image_test.csv` | from `scripts/eval.py` |
| `analysis/` | from `scripts/analyze.py`: scatter, error histogram, stratified bars, Bland-Altman |

Do not commit `data/`, `runs/` or checkpoints (they are in `.gitignore`).

## 4. Speed

On the CPU used for testing, one training step with batch 4 takes about 8 s
and full-test evaluation of 214 Arbeitsplatz images about 3 minutes. On an
RTX-class GPU an Arbeitsplatz epoch (11,691 crops) should take a few minutes.
`train.amp: true` enables mixed precision (off by default to match the
original fp32 runs, A-24).
