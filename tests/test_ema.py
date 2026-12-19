"""Weight averaging: correct average, kept across a resume, used for best.pt."""

from pathlib import Path

import torch

from crowdcount.data.synthetic import make_arbeitsplatz
from crowdcount.engine import Trainer
from crowdcount.engine.ema import ModelEMA
from crowdcount.utils import load_config

ROOT = Path(__file__).resolve().parents[1]


def test_average_matches_direct_computation():
    m = torch.nn.Sequential(torch.nn.Conv2d(1, 1, 1), torch.nn.BatchNorm2d(1))
    ema, want = ModelEMA(m, decay=0.5), m[0].weight.detach().clone()
    for i in range(1, 30):
        with torch.no_grad():
            m[0].weight.add_(1.0)
            m[1].num_batches_tracked.add_(1)
        ema.update(m)
        d = min(0.5, (1 + i) / (10 + i))
        want = d * want + (1 - d) * m[0].weight.detach()
    assert torch.allclose(ema.model[0].weight, want)
    assert ema.model[1].num_batches_tracked == 29
    assert not ema.model[0].weight.requires_grad


def test_resume_keeps_the_average_and_best_uses_it(tmp_path):
    data = tmp_path / "data"
    make_arbeitsplatz(data, specs=[(160, 128, 20), (150, 100, 5), (128, 128, 8)])

    def trainer(run, epochs, resume=None):
        cfg = load_config(ROOT / "configs/arbeitsplatz/csrnetpp_final.yaml", [
            f"data.root={data}", "data.num_workers=0", "data.batch_size=2", "data.num_crops=2",
            "data.crop_size=64", "model.pretrained=false", "device=cpu", "train.epochs=3",
            "train.val_every=1", "optim.warmup_epochs=1", "train.ema_decay=0.9"])
        t = Trainer(cfg, tmp_path / run, resume=resume)
        t.epochs = epochs
        return t

    trainer("full", 3).fit()
    trainer("cut", 2).fit()
    trainer("cut", 3, resume="auto").fit()
    a, b = (torch.load(tmp_path / r / "last.pt", weights_only=False) for r in ("full", "cut"))
    assert a["ema"]["updates"] == b["ema"]["updates"] == 9
    for k, v in a["ema"]["model"].items():
        assert torch.allclose(v.float(), b["ema"]["model"][k].float(), atol=1e-6), k
    last, best = b, torch.load(tmp_path / "cut" / "best.pt", weights_only=False)
    if best["epoch"] == last["epoch"]:
        assert all(torch.equal(best["model"][k], v) for k, v in last["ema"]["model"].items())
    k = "frontend.0.weight"
    assert torch.equal(best["model"][k], best["ema"]["model"][k])
