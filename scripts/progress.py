"""Show how far every thesis experiment is (Markdown table).

    python scripts/progress.py
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from crowdcount.utils import load_config  # noqa: E402

ORDER = ["arbeitsplatz/csrnetpp_final", "arbeitsplatz/csrnet_baseline",
         "arbeitsplatz/hybrid_csrnet", "arbeitsplatz/csrnetpp_l1_ssim_count",
         "jhu/csrnetpp", "jhu/csrnet_baseline", "jhu/mambavision_count"]


def main():
    print("| Experiment | Epochs done | Best validation MAE | Test MAE |")
    print("|---|---|---|---|")
    for exp in ORDER:
        cfg = load_config(ROOT / "configs" / f"{exp}.yaml")
        run = ROOT / "runs" / cfg["name"]
        done, val, test = 0, "", ""
        if (run / "history.csv").exists():
            with open(run / "history.csv", newline="") as f:
                rows = [r for r in csv.DictReader(f) if (r["epoch"] or "").isdigit()]
            done = max((int(r["epoch"]) for r in rows), default=0)
            maes = [float(r["val_mae"]) for r in rows if r.get("val_mae")]
            val = f"{min(maes):.2f}" if maes else ""
        if (run / "metrics_test.json").exists():
            test = f"{json.loads((run / 'metrics_test.json').read_text())['metrics']['mae']:.2f}"
        print(f"| {cfg['name']} | {done} / {cfg['train']['epochs']} | {val} | {test} |")


if __name__ == "__main__":
    main()
