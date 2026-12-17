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
python -m pytest -q tests                                   # CPU unit tests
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

## Repository layout

```
crowdcount/data/   density maps, transforms, Arbeitsplatz + JHU-CROWD++ datasets, loaders
configs/data/      dataset settings
scripts/           check_data.py
tests/             CPU-only tests
legacy/            the original CSRNet++ scripts, kept unchanged for reference
docs/              notes on data and assumptions
```
