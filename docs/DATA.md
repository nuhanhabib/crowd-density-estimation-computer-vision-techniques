# Data pipeline

## Datasets

| Dataset | Format | Train / Val / Test (thesis) | Point used |
|---|---|---|---|
| Arbeitsplatz | Roboflow COCO JSON (person boxes) | 1,299 / 113 / 214 | box centre |
| JHU-CROWD++ | `images/` + `gt/*.txt` (`x y w h o b`) | 2,272 / 500 / 1,600 | head (x, y) |

The two datasets are always trained and evaluated separately.

## Test images that are also in train

`scripts/find_repeats.py` compares the test images with the training images and
writes the matches to `configs/data/<dataset>_test_repeats.csv`. In the
Arbeitsplatz export, 95 of the 214 test images are copies of training photos
(often colour against greyscale). A model can score better on those by
remembering them, so `results/unseen.md` reports the other 119 images
separately. In JHU-CROWD++, only 6 of the 1,600 test images are
repeats (13 matches, 7 of them false when checked by eye), so no list is kept.

## Density maps

Same convention as the original CSRNet++ code (`legacy/dataset_csrnetpp.py`):

- maps are built at stride 8 (a 512x512 crop gives a 64x64 map);
- adaptive Gaussian per head: sigma = 0.3 x mean distance to the 3 nearest
  heads, clipped to [1, 20]; a single head uses sigma = 4;
- kernels are truncated at 4 sigma and zero-padded at the border, so heads
  that touch the border lose a little mass and `sum(density)` can be slightly
  below the head count. `preserve_count: true` renormalises each kernel so the
  sum equals the count exactly; it is off by default to match the thesis runs.

The new implementation adds one small kernel patch per head instead of
filtering a full-size canvas per head. `tests/test_density.py` checks it
against the legacy function (max difference below 1e-6), and
`tests/test_datasets.py` checks that with the same seed the new Arbeitsplatz
loader returns exactly the same crops, maps and counts as the legacy loader.

## Augmentation (training)

In this order, each step with the same random draws as the original code:

1. (JHU only) cap the longest side at 2048 px [A-14]
2. random scale 0.8 to 1.2 (bilinear) — disable with `scale_range: null`
3. pad to at least 512 x 512 with black
4. random 512 x 512 crop, keep the heads inside it
5. horizontal flip with p = 0.5
6. colour jitter (brightness, contrast, saturation 0.2, hue 0.1)
7. ImageNet normalisation

Each training image is sampled 9 times per epoch (`num_crops`).

## Evaluation

Whole images, longest side capped at 2048 px, padded on the right/bottom to a
multiple of 8, batch size 1. JHU evaluation maps can be cached as `.npy` files
with `cache_dir` [A-13].

## Assumptions used here

- A-13: JHU maps use the same kernel as Arbeitsplatz; evaluation maps are cached.
- A-14: JHU images are capped to a longest side of 2048 px for training and evaluation.
- A-17: JHU occlusion, blur, weather and distractor labels are not used.
