# Results (test split)

| Dataset | Model | MAE (thesis) | RMSE (thesis) | PSNR (thesis) | SSIM (thesis) | Best val MAE (epoch) |
|---|---|---|---|---|---|---|
| Arbeitsplatz | CSRNet | 31.43 (33.82) | 56.61 (64.18) | 22.55 (21.99) | 0.6713 (0.6176) | 38.87 (20) |
| Arbeitsplatz | CSRNet++ (final) | 27.79 (24.82) | 53.16 (51.83) | 23.11 (23.50) | 0.7452 (0.7445) | 35.86 (27) |
| arbeitsplatz | arbeitsplatz_csrnetpp_improved | 28.74 (-) | 53.10 (-) | 23.11 (-) | 0.7456 (-) | 33.98 (12) |

## Other metrics

| Model | MAPE % | NAE | GAME(1) | GAME(2) | GAME(3) | R^2 | r | <10% | <25% | <50% |
|---|---|---|---|---|---|---|---|---|---|---|
| Arbeitsplatz CSRNet | 22.88 | 0.1626 | 36.45 | 44.69 | 56.76 | 0.9264 | 0.9649 | 38.32 | 73.83 | 94.86 |
| Arbeitsplatz CSRNet++ (final) | 19.79 | 0.1437 | 33.10 | 41.47 | 51.78 | 0.9351 | 0.9682 | 39.25 | 79.44 | 95.79 |
| arbeitsplatz arbeitsplatz_csrnetpp_improved | 19.27 | 0.1486 | 33.59 | 41.93 | 52.62 | 0.9352 | 0.9692 | 40.19 | 82.24 | 97.66 |
