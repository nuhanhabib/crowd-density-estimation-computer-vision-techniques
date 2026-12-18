import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from crowdcount.losses import build_loss
from crowdcount.metrics.counting import game_score, per_image_metrics, psnr_score, ssim_score, summarize

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "legacy"))


def _maps(seed=0):
    g = torch.Generator().manual_seed(seed)
    gt = torch.rand(4, 1, 32, 32, generator=g) * 0.05
    pred = (gt + 0.01 * torch.randn(4, 1, 32, 32, generator=g)).clamp(min=0)
    return pred, gt


@pytest.mark.parametrize("ssim_w,count_w", [(0.0, 0.001), (0.05, 0.5), (0.1, 0.05)])
def test_combined_loss_matches_original(ssim_w, count_w):
    legacy = pytest.importorskip("train_csrnetpp")
    pred, gt = _maps()
    old, _ = legacy.CombinedLoss(1000.0, ssim_w, count_w)(pred, gt)
    new, _ = build_loss("combined", scale=1000.0, ssim_weight=ssim_w, count_weight=count_w)(pred, gt)
    assert torch.allclose(old, new, rtol=1e-5)


def test_mse_count_loss():
    pred, gt = _maps()
    loss, parts = build_loss("mse", scale=1000.0, count_weight=0.01)(pred, gt)
    expect = 1000 * ((pred - gt) ** 2).mean() + 0.01 * (pred.sum((1, 2, 3)) - gt.sum((1, 2, 3))).abs().mean()
    assert torch.allclose(loss, expect)
    # zero-weight keys from a base config are ignored, non-zero ones rejected
    build_loss("mse", scale=1000.0, count_weight=0.0, ssim_weight=0.0)
    with pytest.raises(ValueError):
        build_loss("mse", ssim_weight=0.1)


def test_metrics_match_original_evaluation():
    legacy = pytest.importorskip("evaluate_csrnetpp")
    pred, gt = _maps(1)
    p, g = pred[0, 0], gt[0, 0]
    assert ssim_score(p, g) == pytest.approx(legacy.ssim_score(p, g), rel=1e-6)
    assert psnr_score(p, g) == pytest.approx(legacy.psnr_score(p, g), rel=1e-6)
    for L in (0, 1, 2, 3):
        assert game_score(p, g, L) == pytest.approx(legacy.game_score(p, g, L), rel=1e-6)


def test_summary_values():
    rows = []
    for pc, gc in [(10, 12), (50, 40), (100, 100)]:
        d = torch.zeros(8, 8)
        d[0, 0] = pc
        gd = torch.zeros(8, 8)
        gd[0, 0] = gc
        rows.append(per_image_metrics(d, gd, float(gc)))
    s = summarize(rows)
    assert s["mae"] == pytest.approx(4.0)
    assert s["rmse"] == pytest.approx(np.sqrt((4 + 100) / 3))
    assert s["nae"] == pytest.approx(4.0 / (152 / 3))
    assert s["pct_under_25"] == pytest.approx(100 * 2 / 3)
