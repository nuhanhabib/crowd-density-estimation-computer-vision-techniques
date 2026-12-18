"""Statistical analysis and thesis figures from an evaluation CSV.

    python scripts/analyze.py --per-image runs/<name>/per_image_test.csv

Writes analysis.json (density-stratified MAE, error distribution,
calibration, error bands, worst/best cases) and scatter.png,
error_histogram.png, stratified_bars.png, bland_altman.png.
Density bins default to the thesis Arbeitsplatz bins (0-50, 50-150,
150-300, >=300); pass --bins for other datasets, e.g. --bins 0 100 500 1000 3000.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from crowdcount.metrics import analysis as A  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--per-image", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--bins", nargs="+", type=float, default=[0, 50, 150, 300])
    args = ap.parse_args()

    with open(args.per_image) as f:
        rows = [{k: (v if k == "name" else float(v)) for k, v in r.items()}
                for r in csv.DictReader(f)]
    for r in rows:
        r["image_name"] = r["name"]
    edges = list(args.bins) + [float("inf")]
    bins = list(zip(edges[:-1], edges[1:]))
    out = Path(args.out) if args.out else Path(args.per_image).parent / "analysis"
    out.mkdir(parents=True, exist_ok=True)

    strat = A.density_stratified_mae(rows, bins)
    dist = A.error_distribution(rows)
    calib = A.calibration_analysis(rows)
    bands = A.error_band_accuracy(rows)
    cases = A.find_failure_success(rows)
    A.plot_scatter(rows, out / "scatter.png", calib)
    A.plot_error_histogram(rows, out / "error_histogram.png")
    A.plot_stratified_bars(strat, out / "stratified_bars.png")
    A.plot_bland_altman(rows, out / "bland_altman.png")
    keep = ("image_name", "gt_count", "pred_count", "signed_err", "abs_err", "rel_err")
    cases = {k: [{c: r[c] for c in keep} for r in v] for k, v in cases.items()}
    with open(out / "analysis.json", "w") as f:
        json.dump({"density_stratified": strat, "error_distribution": dist,
                   "calibration": calib, "error_bands": bands, "cases": cases}, f, indent=2)

    print("density-stratified MAE:")
    for b in strat:
        print(f"  {b['label']:>10s}: n={b['n']:4d}  MAE={b['mae']:.2f}  RelMAE={b['rel_mae']:.1f}%")
    print(f"calibration: slope {calib['slope']:.3f}, intercept {calib['intercept']:.2f}, "
          f"R^2 {calib['r_squared']:.4f}, r {calib['pearson_r']:.4f}")
    print(f"signed error: mean {dist['signed']['mean']:.2f}, median {dist['signed']['median']:.2f}")
    print(f"saved analysis.json and 4 plots to {out}")


if __name__ == "__main__":
    main()
