# Results on unseen test images

Some test photos are also in the training folder, as colour or greyscale copies.
"Unseen" leaves those photos out. The models were not retrained or tested again:
both parts come from the saved per-image results.

| Dataset | Model | Test images | Number | MAE | RMSE | PSNR | SSIM |
|---|---|---|---|---|---|---|---|
| Arbeitsplatz | CSRNet | unseen | 119 | 34.11 | 59.24 | 22.10 | 0.6764 |
| Arbeitsplatz | CSRNet++ (final) | unseen | 119 | 33.78 | 66.05 | 22.31 | 0.7407 |
| Arbeitsplatz | CSRNet++ (steadier training) | unseen | 119 | 30.75 | 59.97 | 22.90 | 0.7573 |
| Arbeitsplatz | CSRNet++ (L1+SSIM+count) | unseen | 119 | 34.88 | 68.05 | 11.16 | 0.6790 |
| Arbeitsplatz | First Hybrid CSRNet | unseen | 119 | 36.12 | 65.73 | 22.07 | 0.6685 |
| Arbeitsplatz | CSRNet | repeated | 95 | 28.07 | 53.13 | 23.11 | 0.6649 |
| Arbeitsplatz | CSRNet++ (final) | repeated | 95 | 20.29 | 30.03 | 24.12 | 0.7509 |
| Arbeitsplatz | CSRNet++ (steadier training) | repeated | 95 | 26.23 | 42.95 | 23.37 | 0.7308 |
| Arbeitsplatz | CSRNet++ (L1+SSIM+count) | repeated | 95 | 21.97 | 40.28 | 10.63 | 0.6426 |
| Arbeitsplatz | First Hybrid CSRNet | repeated | 95 | 17.85 | 33.40 | 23.01 | 0.6550 |
