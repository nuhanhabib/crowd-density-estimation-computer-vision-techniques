# Results (test split)

| Dataset | Model | MAE (thesis) | RMSE (thesis) | PSNR (thesis) | SSIM (thesis) | Best val MAE (epoch) |
|---|---|---|---|---|---|---|
| Arbeitsplatz | First Hybrid CSRNet | 28.01 (39.06) | 53.83 (70.25) | 22.48 (20.93) | 0.6625 (0.5671) | 38.52 (30) |
| Arbeitsplatz | CSRNet++ (L1+SSIM+count) | 29.15 (38.50) | 57.40 (72.26) | 10.93 (10.54) | 0.6629 (0.7258) | 36.43 (75) |
| Arbeitsplatz | CSRNet | 31.43 (33.82) | 56.61 (64.18) | 22.55 (21.99) | 0.6713 (0.6176) | 38.87 (20) |
| Arbeitsplatz | CSRNet++ (final) | 27.79 (24.82) | 53.16 (51.83) | 23.11 (23.50) | 0.7452 (0.7445) | 35.86 (27) |
| Arbeitsplatz | CSRNet++ (steadier training) | 28.74 (-) | 53.10 (-) | 23.11 (-) | 0.7456 (-) | 33.98 (12) |
| JHU-CROWD++ | CSRNet++ | 82.84 (85.56) | 348.32 (350.93) | 23.46 (23.74) | 0.7651 (0.7563) | 66.20 (18) |

## Other metrics

| Model | MAPE % | NAE | GAME(1) | GAME(2) | GAME(3) | R^2 | r | <10% | <25% | <50% |
|---|---|---|---|---|---|---|---|---|---|---|
| Arbeitsplatz CSRNet | 22.88 | 0.1626 | 36.45 | 44.69 | 56.76 | 0.9264 | 0.9649 | 38.32 | 73.83 | 94.86 |
| Arbeitsplatz CSRNet++ (final) | 19.79 | 0.1437 | 33.10 | 41.47 | 51.78 | 0.9351 | 0.9682 | 39.25 | 79.44 | 95.79 |
| Arbeitsplatz CSRNet++ (steadier training) | 19.27 | 0.1486 | 33.59 | 41.93 | 52.62 | 0.9352 | 0.9692 | 40.19 | 82.24 | 97.66 |
| Arbeitsplatz CSRNet++ (L1+SSIM+count) | 19.85 | 0.1507 | 40.42 | 54.56 | 70.13 | 0.9243 | 0.9660 | 40.65 | 80.84 | 95.79 |
| Arbeitsplatz First Hybrid CSRNet | 21.93 | 0.1449 | 34.88 | 44.60 | 56.40 | 0.9334 | 0.9672 | 42.52 | 77.57 | 93.46 |
| JHU-CROWD++ CSRNet++ | 44.54 | 0.2540 | 91.27 | 99.20 | 110.02 | 0.7679 | 0.9172 | 32.96 | 67.23 | 89.41 |
