# Crowd Density Estimation in Religious and Public Gatherings

Thesis project (group T2520696): crowd counting and density estimation with
CSRNet-based models (CSRNet, Hybrid CSRNet, CSRNet++) and MambaVision-Count,
evaluated on JHU-CROWD++ and the Arbeitsplatz (Roboflow) crowd dataset.

Work is developed on feature branches and merged into `main` through pull requests.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt     # on a GPU machine install the CUDA build of torch first
```

## Data

Datasets are not stored in Git. Put them under `data/`:

```
data/arbeitsplatz/        Roboflow "COCO JSON" export: train/ valid/ test/,
                          each with _annotations.coco.json and the images
data/jhu_crowd_v2.0/      JHU-CROWD++ release: train/ val/ test/,
                          each with images/, gt/*.txt and image_labels.txt
```

- Arbeitsplatz: https://universe.roboflow.com/arbeitsplatz/crowd-counting-tvpqo/dataset/1
- JHU-CROWD++: http://www.crowd-counting.com

See [docs/DATA.md](docs/DATA.md) for the density-map convention and augmentation.

### Check the pipeline

```bash
python -m pytest -q tests                                   # CPU tests (about 2 min)
python scripts/check_data.py --dry-run                      # synthetic data, no download
python scripts/check_data.py --dataset arbeitsplatz --root data/arbeitsplatz --preview 3
python scripts/check_data.py --dataset jhu --root data/jhu_crowd_v2.0 --cache-dir cache/jhu
```

### Use in code

```python
from crowdcount.data import build_dataloader

train_loader = build_dataloader("arbeitsplatz", "data/arbeitsplatz", "train", batch_size=8)
val_loader = build_dataloader("arbeitsplatz", "data/arbeitsplatz", "valid")
for batch in train_loader:
    images, density, count = batch["image"], batch["density"], batch["count"]
```

## Models, training and evaluation

| Model | Config | Parameters |
|---|---|---|
| CSRNet (baseline) | `configs/arbeitsplatz/csrnet_baseline.yaml` | 16.26M |
| First Hybrid CSRNet | `configs/arbeitsplatz/hybrid_csrnet.yaml` | 20.24M (+3.97M) |
| CSRNet++ (final) | `configs/arbeitsplatz/csrnetpp_final.yaml` | 16.36M (+0.097M) |
| CSRNet++ (L1+SSIM+count) | `configs/arbeitsplatz/csrnetpp_l1_ssim_count.yaml` | 16.36M |
| MambaVision-Count | `configs/jhu/mambavision_count.yaml` | 31.68M |
| JHU-CROWD++ runs | `configs/jhu/*.yaml` | |

```bash
python scripts/count_params.py                                       # parameter check
python scripts/train.py configs/arbeitsplatz/csrnetpp_final.yaml     # train (GPU)
python scripts/eval.py --checkpoint runs/arbeitsplatz_csrnetpp_final/best.pt --split test
python scripts/analyze.py --per-image runs/arbeitsplatz_csrnetpp_final/per_image_test.csv
python scripts/infer.py --checkpoint runs/arbeitsplatz_csrnetpp_final/best.pt --images photo.jpg
python scripts/run_ablation.py                                       # Table 5.3, all rows
python scripts/overfit_check.py configs/arbeitsplatz/csrnetpp_final.yaml   # sanity check
python scripts/collect_results.py                                    # results table vs thesis
python scripts/thesis_figures.py --out results/thesis                 # statistics and figures of the results chapter
bash scripts/run_all.sh                                              # everything, in order
```

Any config value can be changed from the command line, e.g.
`--set data.root=/path/to/data train.epochs=50`. See [docs/TRAINING.md](docs/TRAINING.md)
for the GPU workflow and [docs/ASSUMPTIONS.md](docs/ASSUMPTIONS.md) for details that
were not recorded and had to be assumed.

## Repository layout

```
crowdcount/data/     density maps, transforms, Arbeitsplatz + JHU-CROWD++ datasets, loaders
crowdcount/models/   CSRNet, Hybrid CSRNet, CSRNet++, MambaVision-Count and shared blocks
crowdcount/losses/   combined L1 + SSIM + count loss, MSE + count loss
crowdcount/metrics/  thesis metric suite and statistical analysis
crowdcount/engine/   trainer, scheduler, checkpoints
configs/             dataset settings and one file per experiment
scripts/             check_data, train, eval, analyze, infer, count_params, run_ablation,
                     overfit_check, collect_results, setup_gpu.sh, run_all.sh
tests/             CPU-only tests
legacy/            the original CSRNet++ scripts, kept unchanged for reference
docs/              notes on data and assumptions
```
