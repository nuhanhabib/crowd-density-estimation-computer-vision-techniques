# Assumption register

Details the thesis, slides and run logs do not record. Each is marked
`[A-nn]` where it is used. Please correct any that do not match what was run.

| ID | Missing detail | Value used | Where |
|---|---|---|---|
| A-01 | Library versions | Python 3.10+, PyTorch 2.x; actual versions saved in every run's `env.json` | requirements.txt |
| A-02 | pytorch_msssim installed? | Yes (falls back to the same manual SSIM as the original code) | losses/ssim.py |
| A-03 | Random seed | 42 | configs |
| A-04 | Baseline optimiser, LR, epochs, loss scale | Adam, one constant LR 1e-5, batch 8, same crops, MSE x 1000, 100 epochs | configs/*/csrnet_baseline.yaml |
| A-05 | Baseline head init / output ReLU | 1x1 conv, N(0, 0.01), no output ReLU (original CSRNet) | models/csrnet.py |
| A-06 | Scale augmentation on baseline / Hybrid? | No (added in CSRNet++) | configs |
| A-07 | Hybrid branch widths (not in the thesis) | 3 branches 512-304-128-64 at dilation 1/2/3, concat, 1x1 to 64: 20.24M total, +3.97M (thesis: "about 20M, about +4M") | models/hybrid_csrnet.py |
| A-09 | Hybrid loss scale | 1000 (thesis: "at least 20") | configs/arbeitsplatz/hybrid_csrnet.yaml |
| A-10 | Hybrid epochs / LR | 100 epochs, LR 1e-5 / 1e-4, warm-up + cosine | same |
| A-11 | MambaVision variant (not in the thesis) | MambaVision-T, ImageNet-1K weights (NVlabs) | models/mambavision_count.py |
| A-12 | MambaVision-Count dual-branch head (not in the thesis) | Density branch: FPN-style decoder on stride 8/16/32 features to a stride-8 map, linear output (a final ReLU stopped learning in the overfit check). Count branch: pooled last stage, MLP, predicts log(1 + count), L1 loss weight 1. Evaluation uses the density-map sum like every other model. AdamW, batch 4 (Table 4.5) | same, configs/*/mambavision_count.yaml |
| A-13 | JHU density maps | Same kernel as Arbeitsplatz; evaluation maps cached | data/jhu.py |
| A-14 | JHU image size | Longest side capped at 2048 px for training and evaluation | configs/data/jhu.yaml |
| A-16 | JHU epochs | CSRNet++ 30, baseline 100 | configs/jhu/*.yaml |
| A-17 | JHU weather / ignore labels | Not used | data/jhu.py |
| A-23 | Heatmap style | jet colormap, alpha 0.5 | utils/viz.py |
| A-24 | Mixed precision | Off (fp32) | configs |

Also kept from the original code on purpose:

- Validation every 3 epochs for the final run (every 5 for the 100-epoch runs), as in the original commands.
- PSNR and SSIM use each image's ground-truth maximum as the peak value, as in `evaluate_csrnetpp.py`. This is why PSNR can differ a lot between runs (10.54 vs 23.50); the formula is unchanged so results stay comparable with the thesis.
