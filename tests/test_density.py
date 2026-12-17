import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter

from crowdcount.data.density import adaptive_sigmas, generate_density_map

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "legacy"))
legacy = pytest.importorskip("dataset_csrnetpp")


def _points(n, w, h, seed=0):
    rng = np.random.default_rng(seed)
    return np.stack([rng.uniform(0, w - 1, n), rng.uniform(0, h - 1, n)], 1).astype(np.float32)


@pytest.mark.parametrize("n", [0, 1, 2, 7, 60])
@pytest.mark.parametrize("mode", ["adaptive", "fixed"])
def test_matches_legacy_implementation(n, mode):
    pts = _points(n, 64, 48, seed=n)
    if n > 3:  # some heads on the border
        pts[0] = [0.2, 10]
        pts[1] = [63.4, 47.6]
    ours = generate_density_map(pts, (48, 64), mode=mode)
    ref = legacy.generate_density_map(pts, (48, 64), mode=mode)
    np.testing.assert_allclose(ours, ref, atol=1e-6)


def test_interior_points_keep_count():
    pts = _points(50, 60, 60) * 0.5 + 15  # well inside a 60x60 map
    d = generate_density_map(pts, (60, 60), mode="adaptive")
    assert d.min() >= 0
    assert abs(d.sum() - 50) < 1e-3


def test_border_loss_and_preserve_count():
    pts = np.array([[0, 0], [63, 47], [10, 0], [0, 30], [30, 20]], np.float32)
    d = generate_density_map(pts, (48, 64))
    assert d.sum() < len(pts)  # thesis convention: border mass is lost
    d2 = generate_density_map(pts, (48, 64), preserve_count=True)
    assert abs(d2.sum() - len(pts)) < 1e-4
    assert d2.min() >= 0


def test_out_of_range_points_are_clipped_into_map():
    pts = np.array([[-5, -5], [100, 100]], np.float32)
    d = generate_density_map(pts, (10, 10), preserve_count=True)
    assert abs(d.sum() - 2) < 1e-5


def test_sigma_rules():
    assert adaptive_sigmas(np.zeros((0, 2))).shape == (0,)
    assert adaptive_sigmas(np.array([[5, 5]], np.float32))[0] == pytest.approx(4.0)
    # two very close heads -> clipped to min sigma 1
    s = adaptive_sigmas(np.array([[0, 0], [0.5, 0]], np.float32))
    assert np.allclose(s, 1.0)
    # isolated heads -> clipped to max sigma 20
    s = adaptive_sigmas(np.array([[0, 0], [1000, 0]], np.float32))
    assert np.allclose(s, 20.0)


def test_fast_dense_map():
    import time
    pts = _points(5000, 256, 256)
    t = time.time()
    d = generate_density_map(pts, (256, 256))
    assert time.time() - t < 5
    assert d.min() >= 0
