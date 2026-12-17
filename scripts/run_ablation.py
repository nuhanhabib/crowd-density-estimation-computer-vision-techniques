"""Run the Table 5.3 ablation (Arbeitsplatz) one configuration after another,
then evaluate each best checkpoint on the test split and print the table.

    python scripts/run_ablation.py                 # all four rows
    python scripts/run_ablation.py --only csrnetpp_final --set train.epochs=1
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ROWS = [
    ("csrnet_baseline", "CSRNet (baseline)", 33.82),
    ("hybrid_csrnet", "First Hybrid CSRNet", 39.06),
    ("csrnetpp_l1_ssim_count", "CSRNet++ (L1+SSIM+count)", 38.50),
    ("csrnetpp_final", "CSRNet++ (L1 dominant)", 24.82),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config-dir", default=str(ROOT / "configs" / "arbeitsplatz"))
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--runs", default="runs/ablation")
    args = ap.parse_args()

    results = []
    for key, label, thesis_mae in ROWS:
        if args.only and key not in args.only:
            continue
        run_dir = Path(args.runs) / key
        cfg = Path(args.config_dir) / f"{key}.yaml"
        cmd = [sys.executable, str(ROOT / "scripts" / "train.py"), str(cfg),
               "--run-dir", str(run_dir)]
        if args.set:
            cmd += ["--set", *args.set]
        subprocess.run(cmd, check=True)
        subprocess.run([sys.executable, str(ROOT / "scripts" / "eval.py"),
                        "--checkpoint", str(run_dir / "best.pt"), "--split", "test"],
                       check=True)
        m = json.loads((run_dir / "metrics_test.json").read_text())["metrics"]
        results.append((label, thesis_mae, m))

    print(f"\n{'configuration':28s} {'thesis MAE':>10s} {'MAE':>8s} {'RMSE':>8s} "
          f"{'PSNR':>7s} {'SSIM':>7s}")
    for label, t, m in results:
        print(f"{label:28s} {t:10.2f} {m['mae']:8.2f} {m['rmse']:8.2f} "
              f"{m['psnr']:7.2f} {m['ssim']:7.4f}")


if __name__ == "__main__":
    main()
