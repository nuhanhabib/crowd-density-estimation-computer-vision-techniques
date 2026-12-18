"""Training must survive a power cut: resuming gives the same result as an
uninterrupted run, and a damaged checkpoint falls back to the previous one."""

from pathlib import Path

import pytest
import torch

from crowdcount.data.synthetic import make_arbeitsplatz
from crowdcount.engine import Trainer, load_latest_checkpoint, save_checkpoint
from crowdcount.utils import load_config

ROOT = Path(__file__).resolve().parents[1]


def _trainer(data, run, epochs, workers, resume=None):
    cfg = load_config(ROOT / "configs/arbeitsplatz/csrnetpp_final.yaml", [
        f"data.root={data}", f"data.num_workers={workers}", "data.batch_size=2",
        "data.num_crops=2", "data.crop_size=64", "model.pretrained=false", "device=cpu",
        "train.epochs=3", "train.val_every=1", "optim.warmup_epochs=1"])
    t = Trainer(cfg, run, resume=resume)
    t.epochs = epochs  # stop early while keeping the 3-epoch schedule
    return t


@pytest.mark.parametrize("workers", [0, 2])
def test_resumed_run_equals_uninterrupted_run(tmp_path, workers):
    data = tmp_path / "data"
    make_arbeitsplatz(data, specs=[(160, 128, 20), (150, 100, 5), (128, 128, 8)])
    _trainer(data, tmp_path / "full", 3, workers).fit()
    _trainer(data, tmp_path / "cut", 2, workers, resume="auto").fit()
    # the checkpoint of epoch 2 is damaged, so epoch 2 has to run again
    last = tmp_path / "cut" / "last.pt"
    last.write_bytes(last.read_bytes()[:1000])
    t = _trainer(data, tmp_path / "cut", 3, workers, resume="auto")
    assert t.start_epoch == 2
    t.fit()

    a = torch.load(tmp_path / "full" / "last.pt", weights_only=False)
    b = torch.load(last, weights_only=False)
    assert a["epoch"] == b["epoch"] == 3 and a["best_mae"] == pytest.approx(b["best_mae"], rel=1e-4)
    for k in a["model"]:
        assert torch.allclose(a["model"][k].float(), b["model"][k].float(), atol=1e-6), k
    epochs = [r.split(",")[0] for r in (tmp_path / "cut" / "history.csv").read_text().split()[1:]]
    assert epochs == ["1", "2", "3"]


def test_latest_checkpoint_fallback(tmp_path):
    assert load_latest_checkpoint(tmp_path) == (None, None)
    for e in (1, 2):
        save_checkpoint(tmp_path / "last.pt", keep_previous=True, epoch=e)
    assert load_latest_checkpoint(tmp_path)[1]["epoch"] == 2
    (tmp_path / "last.pt").write_bytes(b"")
    path, ckpt = load_latest_checkpoint(tmp_path)
    assert path.name == "last_prev.pt" and ckpt["epoch"] == 1
    (tmp_path / "last_prev.pt").write_bytes(b"damaged")
    with pytest.raises(RuntimeError, match="no readable checkpoint"):
        load_latest_checkpoint(tmp_path)
