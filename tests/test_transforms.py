import random

import numpy as np
from PIL import Image

from crowdcount.data import transforms as PT


def _img(w, h):
    return Image.new("RGB", (w, h), (10, 20, 30))


def test_crop_keeps_only_inside_points():
    pts = np.array([[5, 5], [50, 50], [99, 99], [10, 60]], np.float32)
    img, out = PT.crop(_img(100, 100), pts, 0, 0, 51)
    assert img.size == (51, 51)
    assert sorted(map(tuple, out.tolist())) == [(5, 5), (50, 50)]


def test_hflip_convention():
    pts = np.array([[0, 3], [9, 4]], np.float32)
    _, out = PT.hflip(_img(10, 10), pts)
    assert out.tolist() == [[9, 3], [0, 4]]


def test_pad_to_multiple_and_limit_side():
    img, pts = PT.eval_prepare(_img(3000, 1001), np.array([[2999, 1000]], np.float32), 2048, 8)
    assert img.size[0] % 8 == 0 and img.size[1] % 8 == 0
    assert max(img.size) <= 2048 + 7
    assert pts[0, 0] < 2048


def test_train_augment_output_size_and_points_in_range():
    rng = random.Random(0)
    pts = np.random.default_rng(0).uniform(0, 300, (100, 2)).astype(np.float32)
    for _ in range(20):
        img, out = PT.train_augment(_img(300, 300), pts, crop_size=512, rng=rng)
        assert img.size == (512, 512)
        assert (out >= 0).all() and (out < 512).all()
        assert len(out) == len(pts)  # small image is padded, nothing lost
