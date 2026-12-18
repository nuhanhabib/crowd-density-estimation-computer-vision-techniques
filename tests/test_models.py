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
    assert 3.0 < (hy - base) / 1e6 < 5.0            # thesis: about +4M [A-07]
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
