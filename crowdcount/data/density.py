"""Density-map generation.

Convention (thesis Sec 4.3, same as the surviving dataset_csrnetpp.py):
  * head points are given in the coordinate frame of the density map
    (i.e. already divided by the stride, normally 8);
  * every point is rounded to the nearest pixel and spread with a Gaussian;
  * adaptive mode: sigma = beta * mean distance to the k nearest neighbours
    (k=3, beta=0.3), clipped to [min_sigma, max_sigma] = [1, 20];
    a single point uses fixed_sigma (4.0);
  * the kernel is truncated at 4 sigma and zero-padded at the image border
    (scipy ``gaussian_filter(mode="constant")``).

The legacy code applied ``scipy.ndimage.gaussian_filter`` to a full-size
canvas once per head, which costs O(N * H * W). Here each head adds a small
pre-computed kernel patch instead. The result is numerically the same
(checked in tests/test_density.py) but thousands of times faster on dense
JHU-CROWD++ images.

Mass at the border: because the kernel is zero-padded, a head close to the
image edge loses the part of its Gaussian that falls outside the map, so
``density.sum()`` can be slightly smaller than the head count. This is the
thesis convention and stays the default. ``preserve_count=True`` renormalises
each clipped kernel so that ``density.sum() == len(points)`` exactly.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Optional, Tuple

import numpy as np
from scipy.spatial import cKDTree

# Defaults taken from the surviving code (dataset_csrnetpp.py).
K_NEIGHBOURS = 3
BETA = 0.3
FIXED_SIGMA = 4.0
MIN_SIGMA = 1.0
MAX_SIGMA = 20.0
TRUNCATE = 4.0  # scipy.ndimage.gaussian_filter default


@lru_cache(maxsize=4096)
def _kernel_1d(sigma: float, truncate: float = TRUNCATE) -> np.ndarray:
    """Normalised 1-D Gaussian, identical to scipy.ndimage's internal kernel."""
    radius = int(truncate * float(sigma) + 0.5)
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    phi = np.exp(-0.5 / (sigma * sigma) * x * x)
    phi /= phi.sum()
    phi.setflags(write=False)
    return phi


def adaptive_sigmas(
    points: np.ndarray,
    k_neighbours: int = K_NEIGHBOURS,
    beta: float = BETA,
    fixed_sigma: float = FIXED_SIGMA,
    min_sigma: float = MIN_SIGMA,
    max_sigma: float = MAX_SIGMA,
) -> np.ndarray:
    """Per-point sigma from the mean distance to the k nearest neighbours."""
    n = len(points)
    if n == 0:
        return np.zeros((0,), dtype=np.float32)
    if n == 1:
        sigmas = np.array([fixed_sigma], dtype=np.float32)
    else:
        tree = cKDTree(points)
        k = min(k_neighbours + 1, n)
        dists, _ = tree.query(points, k=k)
        sigmas = beta * dists[:, 1:].mean(axis=1)
    return np.clip(sigmas, min_sigma, max_sigma).astype(np.float32)


def generate_density_map(
    points: np.ndarray,
    map_shape: Tuple[int, int],
    mode: str = "adaptive",
    fixed_sigma: float = FIXED_SIGMA,
    k_neighbours: int = K_NEIGHBOURS,
    beta: float = BETA,
    min_sigma: float = MIN_SIGMA,
    max_sigma: float = MAX_SIGMA,
    preserve_count: bool = False,
    sigmas: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Return an (H, W) float32 density map for ``points`` (N, 2) as (x, y).

    ``sigmas`` may be passed to skip the k-NN search (e.g. when cached).
    """
    H, W = int(map_shape[0]), int(map_shape[1])
    density = np.zeros((H, W), dtype=np.float64)
    points = np.asarray(points, dtype=np.float32).reshape(-1, 2)
    if len(points) == 0 or H == 0 or W == 0:
        return density.astype(np.float32)

    xs = np.clip(np.round(points[:, 0]).astype(np.int64), 0, W - 1)
    ys = np.clip(np.round(points[:, 1]).astype(np.int64), 0, H - 1)

    if mode == "fixed":
        sig = np.full(len(points), fixed_sigma, dtype=np.float32)
    elif mode == "adaptive":
        sig = sigmas if sigmas is not None else adaptive_sigmas(
            points, k_neighbours, beta, fixed_sigma, min_sigma, max_sigma)
    else:
        raise ValueError(f"unknown density mode: {mode!r}")

    for x, y, s in zip(xs, ys, sig):
        k = _kernel_1d(float(s))
        r = (len(k) - 1) // 2
        # Visible window of the kernel, clipped at the map border.
        y0, y1 = max(0, y - r), min(H, y + r + 1)
        x0, x1 = max(0, x - r), min(W, x + r + 1)
        ky = k[y0 - (y - r): y1 - (y - r)]
        kx = k[x0 - (x - r): x1 - (x - r)]
        patch = np.outer(ky, kx)
        if preserve_count:
            total = patch.sum()
            if total > 0:
                patch = patch / total
        density[y0:y1, x0:x1] += patch
    return density.astype(np.float32)


def density_from_image_points(
    points: np.ndarray,
    image_hw: Tuple[int, int],
    downsample_ratio: int = 8,
    **kwargs,
) -> np.ndarray:
    """Density map at stride ``downsample_ratio`` for points in pixel units.

    ``image_hw`` must be divisible by ``downsample_ratio`` (pad first).
    """
    h, w = image_hw
    r = downsample_ratio
    pts = np.asarray(points, dtype=np.float32).reshape(-1, 2) / r
    return generate_density_map(pts, (h // r, w // r), **kwargs)
