# Training on the GPU machine

## Quick version

```bash
bash scripts/setup_gpu.sh --mamba        # once: venv, CUDA PyTorch, packages, tests
source .venv/bin/activate
tmux new -s thesis 'bash scripts/run_all.sh'   # every experiment + results table
```

`run_all.sh` checks the data, then trains, evaluates and analyses each thesis
experiment in turn and finally writes `results/results.md` with every metric
next to the thesis number. It can be started again after an interruption:
finished runs are skipped and unfinished ones resume. The steps below do the
same by hand.

## Short sessions and power cuts

```bash
BACKUP_DIR=/mnt/d/thesis_backup bash scripts/session.sh
```

`session.sh` continues the experiments where they stopped. It can be stopped at
any moment, also by a power cut; at most the epoch in progress is lost. While it
runs, it pushes logs, metrics and figures to the branch `results/training-logs`
every 30 minutes and, with `BACKUP_DIR`, copies the checkpoints there (they are
too large for GitHub). `python scripts/progress.py` shows how far each run is.

Every epoch is seeded by its number, so a resumed run sees the same batches and
crops as an uninterrupted one. If `last.pt` is damaged, the run continues from
`last_prev.pt`, one epoch earlier. If both are damaged, copy `last.pt` back from
the backup folder.

## 1. Setup (manual)

```bash
git clone https://github.com/nuhanhabib/crowd-density-estimation-computer-vision-techniques.git
cd crowd-density-estimation-computer-vision-techniques
python -m venv .venv && source .venv/bin/activate
pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
python -m pytest -q tests
```

RTX 50 cards need a CUDA 12.8 (or newer) PyTorch build and `mamba-ssm` 2.2.6 or
newer; the versions above also run on older RTX cards. The CUDA toolkit used to
build `mamba-ssm` must have the same version as the PyTorch build. On Windows,
use WSL2 with Ubuntu and keep the repository and the data inside the Linux file
system, because reading them from `/mnt/c` is slow.

Put the datasets under `data/` (see the README) and check them:

```bash
python scripts/check_data.py --dataset arbeitsplatz --root data/arbeitsplatz
python scripts/check_data.py --dataset jhu --root data/jhu_crowd_v2.0 --cache-dir cache/jhu
```

The first training run downloads the ImageNet VGG-16 weights (about 530 MB)
to `~/.cache/torch`. If they cannot be downloaded, training stops with an
error instead of silently starting from random weights.

## 2. Suggested order (plan Step 5)

0. Overfit check (a few minutes per model): each model must memorise 10 fixed crops.
   `python scripts/overfit_check.py configs/arbeitsplatz/csrnetpp_final.yaml --set data.root=data/arbeitsplatz`
   It prints PASS or FAIL. A FAIL means something is broken; do not start long runs.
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
   export CUDA_HOME=/usr/local/cuda-12.8 PATH=/usr/local/cuda-12.8/bin:$PATH
   pip install einops timm==1.0.15 transformers==4.50.0 "setuptools<81" packaging ninja
   MAMBA_FORCE_BUILD=TRUE pip install mamba-ssm==2.2.6.post3 --no-build-isolation
   pip install mambavision==1.2.0 --no-deps
   ```

   Without `mamba-ssm` the model still runs, using a plain PyTorch version of
   the scan that is far too slow for real training (it is what the CPU tests
   use). The training log prints a warning in that case. The MambaVision-T
   ImageNet weights are downloaded from Hugging Face on first use.

Long runs: start them inside `tmux` so they survive a closed terminal.
Interrupted runs continue with `--run-dir runs/<name> --resume auto`.

When the runs are evaluated, `python scripts/collect_results.py` builds
`results/results.md` / `results.csv`: one row per run with MAE, RMSE, PSNR,
SSIM (and the thesis value beside each) plus MAPE, NAE, GAME, R², r and the
accuracy bands, ready for the thesis tables.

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
`train.ema_decay: 0.999` averages the weights during training and validates and keeps
the averaged model (off by default, the original runs did not use it).
`train.amp: true` enables mixed precision (off by default to match the
original fp32 runs, A-24).
