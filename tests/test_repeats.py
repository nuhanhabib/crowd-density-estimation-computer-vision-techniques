import csv
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

from collect_results import unseen_table  # noqa: E402
from find_repeats import find_repeats  # noqa: E402


def _photo(seed):
    a = np.random.default_rng(seed).integers(0, 255, (8, 8, 3), dtype=np.uint8)
    return Image.fromarray(a).resize((160, 160), Image.BICUBIC)


def test_finds_colour_grey_resized_and_mirrored_copies(tmp_path):
    train = [tmp_path / f"train{i}.png" for i in range(4)]
    for i, p in enumerate(train):
        _photo(i).save(p)
    copies = [_photo(0), _photo(1).convert("L"), _photo(2).resize((100, 130)),
              _photo(3).transpose(Image.FLIP_LEFT_RIGHT), _photo(99)]
    test = [tmp_path / f"test{i}.png" for i in range(5)]
    for im, p in zip(copies, test):
        im.save(p)
    pairs, rest = find_repeats(test, train, workers=1)
    assert [(i, j) for i, j, _ in pairs] == [(0, 0), (1, 1), (2, 2), (3, 3)]
    assert rest < 0.9


def test_unseen_table_splits_the_saved_rows(tmp_path):
    fields = ["name", "gt_count", "pred_count", "psnr", "ssim", "game_1", "game_2", "game_3"]
    with open(tmp_path / "per_image_test.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for n, gt, pred in (("a", 10, 12), ("b", 20, 20), ("c", 30, 20)):
            w.writerow(dict(zip(fields, (n, gt, pred, 20, 0.5, 1, 1, 1))))
    unseen, repeated = unseen_table(tmp_path / "per_image_test.csv", {"b"})
    assert (unseen["n_images"], repeated["n_images"]) == (2, 1)
    assert unseen["mae"] == pytest.approx(6) and repeated["mae"] == 0
    with pytest.raises(ValueError):  # the list belongs to another dataset version
        unseen_table(tmp_path / "per_image_test.csv", {"missing"})
