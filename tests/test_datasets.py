import random
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from crowdcount.data import build_dataloader, build_dataset
from crowdcount.data.synthetic import make_arbeitsplatz, make_jhu

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "legacy"))


@pytest.fixture(scope="module")
def arb_root(tmp_path_factory):
    root = tmp_path_factory.mktemp("arb")
    return root, make_arbeitsplatz(root)


@pytest.fixture(scope="module")
def jhu_root(tmp_path_factory):
    root = tmp_path_factory.mktemp("jhu")
    return root, make_jhu(root)


def _check_train_item(item, crop=512, r=8):
    assert item["image"].shape == (3, crop, crop)
    assert item["density"].shape == (1, crop // r, crop // r)
    assert torch.isfinite(item["image"]).all()
    assert item["density"].min() >= 0
    # density mass is the head count minus a small border loss
    s, c = item["density"].sum().item(), item["count"].item()
    assert s <= c + 1e-3
    assert c - s <= max(1.0, 0.5 * c)


def _check_eval_item(item, true_count, r=8):
    _, H, W = item["image"].shape
    assert H % r == 0 and W % r == 0 and max(H, W) <= 2048 + r
    assert item["density"].shape == (1, H // r, W // r)
    assert item["density"].min() >= 0
    assert item["count"].item() == true_count


@pytest.mark.parametrize("name", ["arbeitsplatz", "jhu"])
def test_train_and_eval_items(name, arb_root, jhu_root):
    root, truth = arb_root if name == "arbeitsplatz" else jhu_root
    train = build_dataset(name, root, "train", num_crops=3)
    assert len(train) == 3 * train.num_images
    for i in range(len(train)):
        _check_train_item(train[i])
    for split in ("valid", "test"):
        ds = build_dataset(name, root, split)
        assert len(ds) == ds.num_images
        for i in range(len(ds)):
            item = ds[i]
            key_split = "val" if (name == "jhu" and split == "valid") else split
            _check_eval_item(item, truth[(key_split, item["name"])])


def test_preserve_count_option(jhu_root):
    root, truth = jhu_root
    ds = build_dataset("jhu", root, "test", preserve_count=True)
    for i in range(len(ds)):
        item = ds[i]
        assert abs(item["density"].sum().item() - item["count"].item()) < 1e-2


def test_loaders_batch_shapes(arb_root):
    root, _ = arb_root
    tl = build_dataloader("arbeitsplatz", root, "train", batch_size=4,
                          num_workers=0, num_crops=2, pin_memory=False)
    b = next(iter(tl))
    assert b["image"].shape == (4, 3, 512, 512)
    assert b["density"].shape == (4, 1, 64, 64)
    assert b["count"].shape == (4,)
    vl = build_dataloader("arbeitsplatz", root, "valid", num_workers=0, pin_memory=False)
    item = next(iter(vl))
    assert item["image"].dim() == 3


def test_eval_density_cache(jhu_root, tmp_path):
    root, _ = jhu_root
    ds = build_dataset("jhu", root, "test", cache_dir=tmp_path)
    first = ds[3]["density"]
    files = list(tmp_path.rglob("*.npy"))
    assert len(files) == 1
    again = ds[3]["density"]
    assert torch.equal(first, again)


def test_same_seed_same_crops(arb_root):
    root, _ = arb_root
    ds = build_dataset("arbeitsplatz", root, "train", num_crops=1)
    out = []
    for _ in range(2):
        random.seed(7)
        torch.manual_seed(7)
        out.append([ds[i] for i in range(len(ds))])
    for a, b in zip(*out):
        assert torch.equal(a["image"], b["image"])
        assert torch.equal(a["density"], b["density"])


def test_matches_legacy_loader(arb_root):
    """Same seed -> identical items as the surviving thesis loader."""
    legacy = pytest.importorskip("dataset_csrnetpp")
    root, _ = arb_root
    for split in ("train", "valid"):
        old = legacy.RoboflowCrowdDatasetPP(str(root), split, num_crops=2)
        new = build_dataset("arbeitsplatz", root, split, num_crops=2)
        assert len(old) == len(new)
        for i in range(len(new)):
            random.seed(100 + i)
            torch.manual_seed(100 + i)
            a = old[i]
            random.seed(100 + i)
            torch.manual_seed(100 + i)
            b = new[i]
            assert torch.allclose(a["image"], b["image"])
            assert torch.allclose(a["density"], b["density"], atol=1e-6)
            assert a["count"].item() == b["count"].item()


def test_jhu_skips_images_without_gt(tmp_path):
    make_jhu(tmp_path, splits=("train",))
    (tmp_path / "train" / "gt" / "0001.txt").unlink()
    with pytest.warns(UserWarning, match="without a gt file"):
        ds = build_dataset("jhu", tmp_path, "train", num_crops=1)
    assert ds.missing_gt == ["0001.jpg"]
    assert "0001.jpg" not in [s["name"] for s in ds.samples]
