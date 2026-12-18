import sys
from pathlib import Path

import pytest
import torch

from crowdcount.models import build_model, count_parameters, get_param_groups

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "legacy"))


@pytest.fixture(scope="module")
def models():
    torch.manual_seed(0)
    return {n: build_model(n, pretrained=False) for n in ("csrnet", "hybrid_csrnet", "csrnetpp")}


@pytest.mark.parametrize("name", ["csrnet", "hybrid_csrnet", "csrnetpp"])
def test_forward_shape_and_gradients(models, name):
    m = models[name]
    m.train()
    x = torch.randn(2, 3, 128, 96)
    y = m(x)
    assert y.shape == (2, 1, 16, 12)
    y.sum().backward()
    for mod in m.new_modules():
        for p in mod.parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all()
    m.zero_grad()


def test_parameter_counts_match_thesis(models):
    base = count_parameters(models["csrnet"])["total"]
    pp = count_parameters(models["csrnetpp"])["total"]
    hy = count_parameters(models["hybrid_csrnet"])["total"]
    assert abs(base / 1e6 - 16.26) < 0.01           # thesis Sec 4.5
    assert abs((pp - base) / 1e6 - 0.098) < 0.002   # thesis: +0.098M
    assert abs(pp / 1e6 - 16.36) < 0.01
    assert abs((hy - base) / 1e6 - 4.0) < 0.1       # thesis: about +4M [A-07]
    assert abs(hy / 1e6 - 20.0) < 0.5              # thesis: about 20M
    m = models["csrnetpp"]
    assert sum(p.numel() for p in m.cbam.parameters()) == 610


def test_csrnetpp_output_non_negative(models):
    m = models["csrnetpp"].eval()
    with torch.no_grad():
        assert (m(torch.randn(1, 3, 64, 64)) >= 0).all()


def test_csrnetpp_matches_original_model():
    legacy = pytest.importorskip("model_csrnetpp")
    old = legacy.CSRNetPP(pretrained=False).eval()
    new = build_model("csrnetpp", pretrained=False).eval()
    new.load_state_dict(old.state_dict())  # identical keys and shapes
    x = torch.randn(1, 3, 64, 80)
    with torch.no_grad():
        assert torch.allclose(old(x), new(x), atol=1e-6)


def test_param_groups_cover_every_parameter_once(models):
    for m in models.values():
        groups = get_param_groups(m, 1e-5, 1e-4)
        ids = [id(p) for g in groups for p in g["params"]]
        assert len(ids) == len(set(ids)) == len(list(m.parameters()))
        assert {g["lr"] for g in groups if g["name"] == "backbone"} == {1e-5}


def test_mambavision_count_cpu(monkeypatch):
    _need_mambavision()
    # an installed mamba-ssm only runs on the GPU, so use the reference scan here
    import mambavision.models.mamba_vision as mv
    from crowdcount.models.selective_scan import selective_scan_ref
    monkeypatch.setattr(mv, "selective_scan_fn", selective_scan_ref)
    torch.manual_seed(0)
    m = build_model("mambavision_count", pretrained=False)
    p = count_parameters(m)
    assert 30e6 < p["backbone"] < 33e6  # MambaVision-T without classifier
    m.train()
    density, log_count = m(torch.randn(2, 3, 96, 128))
    assert density.shape == (2, 1, 12, 16) and log_count.shape == (2,)
    (density.sum() + log_count.sum()).backward()
    assert all(q.grad is not None for q in m.count_head.parameters())
    m.eval()
    with torch.no_grad():
        assert m(torch.randn(1, 3, 104, 136)).shape == (1, 1, 13, 17)  # padded inside


def test_reference_selective_scan_matches_loop():
    from crowdcount.models.selective_scan import selective_scan_ref
    torch.manual_seed(0)
    b, d, n, L = 1, 3, 4, 5
    u, delta = torch.randn(b, d, L), torch.rand(b, d, L)
    A, B, C, D = -torch.rand(d, n), torch.randn(b, n, L), torch.randn(b, n, L), torch.randn(d)
    y = selective_scan_ref(u, delta, A, B, C, D)
    # direct scalar recurrence
    h = torch.zeros(d, n)
    for t in range(L):
        h = torch.exp(delta[0, :, t, None] * A) * h + delta[0, :, t, None] * B[0, :, t] * u[0, :, t, None]
        yt = (h * C[0, :, t]).sum(-1) + D * u[0, :, t]
        assert torch.allclose(y[0, :, t], yt, atol=1e-5)


def _need_mambavision():
    from crowdcount.models.selective_scan import ensure_selective_scan
    ensure_selective_scan()
    pytest.importorskip("mambavision")
