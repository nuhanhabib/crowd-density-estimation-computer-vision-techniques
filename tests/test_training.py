"""End-to-end CPU smoke test: train two tiny epochs, resume, evaluate, infer, analyze."""

import json
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from crowdcount.data.synthetic import make_arbeitsplatz

ROOT = Path(__file__).resolve().parents[1]


def _run(*args):
    subprocess.run([sys.executable, *map(str, args)], check=True, cwd=ROOT,
                   capture_output=True, text=True)


@pytest.mark.parametrize("config", ["csrnetpp_final", "csrnet_baseline", "hybrid_csrnet",
                                    "mambavision_count"])
def test_train_eval_infer_analyze(tmp_path, config):
    if config == "mambavision_count":
        _need_mambavision()
    data = tmp_path / "data"
    make_arbeitsplatz(data, specs=[(320, 256, 20), (300, 200, 5), (256, 256, 0)])
    run = tmp_path / "run"
    sets = [f"data.root={data}", "data.num_workers=0", "data.batch_size=2",
            "data.num_crops=1", "data.crop_size=128", "model.pretrained=false",
            "train.epochs=2", "train.val_every=1", "optim.warmup_epochs=1",
            "train.log_every=1"]
    _run(ROOT / "scripts/train.py", ROOT / f"configs/arbeitsplatz/{config}.yaml",
         "--run-dir", run, "--set", *sets)
    for f in ("best.pt", "last.pt", "history.csv", "config.yaml", "env.json", "train.log"):
        assert (run / f).exists(), f
    assert len((run / "history.csv").read_text().strip().splitlines()) == 3

    # resume one more epoch from last.pt
    _run(ROOT / "scripts/train.py", ROOT / f"configs/arbeitsplatz/{config}.yaml",
         "--run-dir", run, "--resume", run / "last.pt", "--set", *sets[:-3],
         "train.epochs=3", "train.val_every=1", "optim.warmup_epochs=1")
    assert len((run / "history.csv").read_text().strip().splitlines()) == 4

    _run(ROOT / "scripts/eval.py", "--checkpoint", run / "best.pt", "--split", "test",
         "--num-workers", "0")
    m = json.loads((run / "metrics_test.json").read_text())["metrics"]
    assert m["n_images"] == 3 and m["mae"] >= 0
    _run(ROOT / "scripts/analyze.py", "--per-image", run / "per_image_test.csv")
    _run(ROOT / "scripts/collect_results.py", "--runs", run, "--out", tmp_path / "res")
    assert "MAE" in (tmp_path / "res" / "results.md").read_text()
    assert (run / "analysis" / "scatter.png").exists()
    _run(ROOT / "scripts/infer.py", "--checkpoint", run / "best.pt",
         "--images", data / "test", "--out", tmp_path / "inf")
    assert len(list((tmp_path / "inf").glob("*_heatmap.png"))) == 3
    cfg = yaml.safe_load((run / "config.yaml").read_text())
    assert cfg["model"]["name"]


def _need_mambavision():
    from crowdcount.models.selective_scan import ensure_selective_scan
    ensure_selective_scan()
    pytest.importorskip("mambavision")


def test_overfit_check_runs(tmp_path):
    data = tmp_path / "data"
    make_arbeitsplatz(data, specs=[(160, 160, 30), (160, 160, 12)], splits=("train",))
    _run(ROOT / "scripts/overfit_check.py", ROOT / "configs/arbeitsplatz/csrnetpp_final.yaml",
         "--images", 2, "--crop", 64, "--steps", 2, "--target-ratio", 100,
         "--set", f"data.root={data}", "model.pretrained=false")
