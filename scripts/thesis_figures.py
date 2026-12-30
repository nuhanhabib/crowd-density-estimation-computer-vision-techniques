"""Statistics and figures for the thesis results chapter.

    python scripts/thesis_figures.py --out results/thesis
    python scripts/thesis_figures.py --out results/thesis --arbeitsplatz-root data/arbeitsplatz

Reads only the saved results (results/runs/*/per_image_test.csv, history.csv,
metrics_test.json); nothing is trained or tested again. Writes stats.json and
one PDF per figure. With --arbeitsplatz-root it also draws the sample photos.

Paired differences between two models use a bootstrap over the test images:
10,000 resamples of per-image absolute errors, 95 % percentile interval. Copies
of one photo in the Arbeitsplatz test set are resampled together. The interval
covers the choice of test images, not the variation between training runs.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
RUNS = REPO / "results/runs"
JHU = {"CSRNet": "jhu_csrnet_baseline", "CSRNet++": "jhu_csrnetpp",
       "MambaVision-Count": "jhu_mambavision_count"}
ARB = {"CSRNet": "arbeitsplatz_csrnet_baseline",
       "Hybrid CSRNet": "arbeitsplatz_hybrid_csrnet",
       "CSRNet++ (L1+SSIM+count)": "arbeitsplatz_csrnetpp_l1_ssim_count",
       "CSRNet++ (initial)": "arbeitsplatz_csrnetpp_final",
       "CSRNet++ (revised)": "arbeitsplatz_csrnetpp_improved"}
BANDS = [(0, 50), (50, 150), (150, 300), (300, float("inf"))]
BAND_NAMES = ["0-50", "50-150", "150-300", "300 or more"]
INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
COLOR = {"CSRNet": BLUE, "CSRNet++": ORANGE, "MambaVision-Count": AQUA}
N_BOOT = 10_000


def load(run):
    with open(RUNS / run / "per_image_test.csv", newline="") as f:
        return {r["name"]: {k: float(v) for k, v in r.items() if k != "name"}
                for r in csv.DictReader(f)}


def photo(name):
    return name.split(".rf.")[0]


def column(run, names, key):
    return np.array([run[n][key] for n in names])


def summary(run, names):
    err, gt = column(run, names, "signed_err"), column(run, names, "gt_count")
    rel = np.abs(err[gt > 0]) / gt[gt > 0] * 100
    slope, _ = np.polyfit(gt, gt + err, 1)
    sq = np.sort(err ** 2)[::-1]
    out = {"n": len(names), "mae": np.abs(err).mean(), "rmse": np.sqrt((err ** 2).mean()),
           "median_abs_err": np.median(np.abs(err)), "mape": rel.mean(),
           "bias": err.mean(), "median_err": np.median(err),
           "loa_low": err.mean() - 1.96 * err.std(), "loa_high": err.mean() + 1.96 * err.std(),
           "slope": slope, "pearson_r": np.corrcoef(gt, gt + err)[0, 1],
           "r2": 1 - (err ** 2).sum() / ((gt - gt.mean()) ** 2).sum(),
           "top5_share_of_squared_error": sq[:5].sum() / sq.sum()}
    for t in (10, 25, 50):
        out[f"within_{t}"] = (rel < t).mean() * 100
    for k in ("psnr", "ssim", "game_1", "game_2", "game_3"):
        out[k] = column(run, names, k).mean()
    out["bands"] = {}
    for label, (lo, hi) in zip(BAND_NAMES, BANDS):
        m = (gt >= lo) & (gt < hi)
        out["bands"][label] = {"n": int(m.sum()), "mae": np.abs(err[m]).mean(),
                               "bias": err[m].mean(),
                               "relative": np.abs(err[m]).sum() / gt[m].sum() * 100}
    return out


def difference(a, b, names, key="abs_err"):
    """Mean of key(a) - key(b) with a 95 % bootstrap interval, grouped by photo."""
    groups = defaultdict(list)
    for n in names:
        groups[photo(n)].append(a[n][key] - b[n][key])
    total = np.array([sum(v) for v in groups.values()])
    size = np.array([len(v) for v in groups.values()])
    pick = np.random.default_rng(0).integers(0, len(total), (N_BOOT, len(total)))
    boot = total[pick].sum(1) / size[pick].sum(1)
    low, high = np.percentile(boot, [2.5, 97.5])
    return {"diff": total.sum() / size.sum(), "low": low, "high": high, "photos": len(total)}


def history(run):
    """Epochs and validation MAE of the validated epochs."""
    with open(RUNS / run / "history.csv", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["val_mae"]]
    return [int(r["epoch"]) for r in rows], [float(r["val_mae"]) for r in rows]


def tidy(ax, grid="x"):
    ax.set_axisbelow(True)
    ax.grid(axis=grid, color=GRID, lw=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
    ax.tick_params(colors=MUTED, length=0)
    ax.title.set_color(INK)


def bars(ax, names, values, colors, title, fmt):
    y = np.arange(len(names))[::-1]
    ax.barh(y, values, height=0.55, color=colors)
    ax.set_yticks(y, names, color=INK)
    ax.set_xlim(0, max(values) * 1.18)
    for yi, v in zip(y, values):
        ax.text(v + max(values) * 0.015, yi, fmt.format(v), va="center", color=INK)
    ax.set_title(title, loc="left")
    tidy(ax)


def save(fig, out, name):
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight", metadata={"CreationDate": None})
    plt.close(fig)


def draw(stats, jhu, arb, names, unseen, out):
    sj, sa, su = stats["jhu"], stats["arbeitsplatz_all"], stats["arbeitsplatz_unseen"]
    models = list(JHU)
    colors = [COLOR[m] for m in models]

    fig, ax = plt.subplots(1, 2, figsize=(7, 1.7), sharey=True)
    bars(ax[0], models, [sj[m]["mae"] for m in models], colors, "MAE (lower is better)", "{:.1f}")
    bars(ax[1], models, [sj[m]["rmse"] for m in models], colors, "RMSE (lower is better)", "{:.1f}")
    save(fig, out, "jhu_mae_rmse")

    fig, ax = plt.subplots(figsize=(7, 2.7))
    for i, m in enumerate(models):
        v = [b["relative"] for b in sj[m]["bands"].values()]
        x = np.arange(4) + (i - 1) * 0.27
        ax.bar(x, v, width=0.24, color=COLOR[m], label=m)
        for xi, vi in zip(x, v):
            ax.text(xi, vi + 0.8, f"{vi:.0f}", ha="center", color=INK, fontsize=8)
    counts = [b["n"] for b in sj["CSRNet"]["bands"].values()]
    ax.set_xticks(range(4), [f"{b} people\n({n} images)" for b, n in zip(BAND_NAMES, counts)])
    ax.set_ylabel("Error, % of people in band", color=MUTED)
    ax.legend(frameon=False, ncol=3, loc="upper right")
    ax.set_ylim(0, 60)
    tidy(ax, "y")
    save(fig, out, "jhu_density_bands")

    fig, ax = plt.subplots(figsize=(5.2, 2.5))
    y = np.arange(len(ARB))[::-1]
    rep = stats["arbeitsplatz_repeated"]
    for yi, m in zip(y, ARB):
        ax.plot([rep[m]["mae"], su[m]["mae"]], [yi, yi], color=AXIS, lw=2, zorder=1)
        ax.text(su[m]["mae"] + 0.5, yi, f"{su[m]['mae']:.1f}", va="center", color=INK)
        ax.text(rep[m]["mae"] - 0.5, yi, f"{rep[m]['mae']:.1f}", va="center", ha="right", color=INK)
    ax.scatter([su[m]["mae"] for m in ARB], y, s=55, color=BLUE, zorder=2, label="Unseen photos (119)")
    ax.scatter([rep[m]["mae"] for m in ARB], y, s=55, color="white", edgecolor=BLUE, lw=1.8,
               zorder=2, label="Photos also in the training folder (95)")
    ax.set_yticks(y, list(ARB), color=INK)
    ax.set_xlim(13, 40)
    ax.set_ylim(-0.5, len(ARB) - 0.5)
    ax.set_xlabel("MAE (lower is better)", color=MUTED)
    ax.legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.4, 1.0))
    tidy(ax)
    save(fig, out, "arbeitsplatz_unseen_repeated")

    fig, axes = plt.subplots(2, 2, figsize=(7, 3.9), gridspec_kw={"height_ratios": [3, 5]})
    for col, key, title, f in ((0, "psnr", "PSNR, dB", "{:.1f}"), (1, "ssim", "SSIM", "{:.3f}")):
        bars(axes[0, col], models, [sj[m][key] for m in models], BLUE, f"JHU-CROWD++: {title}", f)
        bars(axes[1, col], list(ARB), [su[m][key] for m in ARB], BLUE, f"Arbeitsplatz, unseen: {title}", f)
    for a in axes[:, 1]:
        a.set_yticklabels([])
    fig.tight_layout()
    save(fig, out, "density_map_quality")

    fig, ax = plt.subplots(1, 2, figsize=(7, 2.6))
    for m, run in JHU.items():
        ax[0].plot(*history(run), color=COLOR[m], lw=1.6, label=m)
    ax[0].set_title("JHU-CROWD++", loc="left")
    ax[0].set_ylim(0, 175)
    for m, run, c in (("CSRNet", ARB["CSRNet"], BLUE),
                      ("CSRNet++ (initial)", ARB["CSRNet++ (initial)"], ORANGE),
                      ("CSRNet++ (revised)", ARB["CSRNet++ (revised)"], AQUA)):
        ax[1].plot(*history(run), color=c, lw=1.6, label=m)
    ax[1].set_title("Arbeitsplatz", loc="left")
    ax[1].set_ylim(0, 90)
    for a in ax:
        a.set_xlabel("Epoch", color=MUTED)
        a.legend(frameon=False, fontsize=8, loc="lower right")
        tidy(a, "y")
    ax[0].set_ylabel("Validation MAE", color=MUTED)
    save(fig, out, "validation_curves")

    fig, ax = plt.subplots(figsize=(3.6, 2.5))
    d = stats["differences"]
    rows = [("JHU-CROWD++: CSRNet++", d["jhu"]["CSRNet++"]),
            ("JHU-CROWD++: MambaVision-Count", d["jhu"]["MambaVision-Count"])]
    rows += [(f"Arbeitsplatz, unseen: {m}", d["arbeitsplatz_unseen"][m]) for m in list(ARB)[1:]]
    y = np.arange(len(rows))[::-1]
    for yi, (_, r) in zip(y, rows):
        ax.plot([r["low"], r["high"]], [yi, yi], color=BLUE, lw=2)
        ax.scatter(r["diff"], yi, s=45, color=BLUE, zorder=3)
        ax.text(18, yi, f"{r['diff']:+.1f}  [{r['low']:+.1f}, {r['high']:+.1f}]", va="center", color=INK)
    ax.axvline(0, color=INK, lw=0.9)
    ax.set_yticks(y, [r[0] for r in rows], color=INK)
    ax.set_xlim(-16, 17)
    ax.set_xlabel("MAE of the CSRNet baseline minus MAE of the model\n"
                  "(right of zero: better than the baseline)", color=MUTED)
    tidy(ax)
    save(fig, out, "paired_differences")

    fig, ax = plt.subplots(1, 2, figsize=(7, 3.3))
    run, rset = arb["CSRNet++ (revised)"], [n for n in names if n not in set(unseen)]
    ax[0].plot([0, 1300], [0, 1300], color=MUTED, lw=1)
    for sub, face, label in ((rset, "white", "Repeated"), (unseen, BLUE, "Unseen")):
        ax[0].scatter(column(run, sub, "gt_count"), column(run, sub, "pred_count"), s=16,
                      facecolor=face, edgecolor=BLUE, lw=0.8, label=label, alpha=0.85)
    ax[0].set(xlim=(0, 1300), ylim=(0, 1300), title="Arbeitsplatz, CSRNet++ (revised)")
    ax[0].legend(frameon=False, loc="lower right")
    jn = [n for n in jhu["CSRNet++"] if jhu["CSRNet++"][n]["gt_count"] > 0]
    ax[1].plot([1, 12000], [1, 12000], color=MUTED, lw=1)
    ax[1].scatter(column(jhu["CSRNet++"], jn, "gt_count"),
                  np.maximum(column(jhu["CSRNet++"], jn, "pred_count"), 1), s=5, color=BLUE,
                  alpha=0.45, lw=0)
    ax[1].set(xscale="log", yscale="log", xlim=(1, 12000), ylim=(1, 12000),
              title="JHU-CROWD++, CSRNet++ (log scales)")
    for a in ax:
        a.set_xlabel("True count", color=MUTED)
        a.set_box_aspect(1)
        a.title.set_fontsize(9)
        tidy(a, "both")
    ax[0].set_ylabel("Predicted count", color=MUTED)
    save(fig, out, "scatter")

    fig, ax = plt.subplots(1, 2, figsize=(7, 2.8))
    s = su["CSRNet++ (revised)"]
    err = column(run, unseen, "signed_err")
    ax[0].hist(err, bins=np.arange(-420, 421, 20), color=BLUE, edgecolor="white", lw=0.6)
    ax[0].axvline(0, color=INK, lw=0.9)
    ax[0].set(title="Signed error")
    ax[0].set_xlabel("Predicted minus true count", color=MUTED)
    ax[0].set_ylabel("Images", color=MUTED)
    tidy(ax[0], "y")
    ax[1].scatter(column(run, unseen, "gt_count") + err / 2, err, s=14, color=BLUE, alpha=0.7, lw=0)
    for v, ls in ((s["bias"], "-"), (s["loa_low"], "--"), (s["loa_high"], "--")):
        ax[1].axhline(v, color=INK, lw=0.9, ls=ls)
        ax[1].text(1290, v + 8, f"{v:+.1f}", ha="right", color=INK, fontsize=8)
    ax[1].set(title="Bland-Altman", xlim=(0, 1300))
    ax[1].set_xlabel("Mean of true and predicted count", color=MUTED)
    ax[1].set_ylabel("Predicted minus true", color=MUTED)
    tidy(ax[1], "y")
    fig.tight_layout()
    save(fig, out, "error_distribution")


def sample_photos(arb, unseen, root, out):
    """One unseen photo per density band: the one with the median error of the revised model."""
    from PIL import Image

    run, chosen = arb["CSRNet++ (revised)"], []
    for lo, hi in BANDS:
        band = sorted((n for n in unseen if lo <= run[n]["gt_count"] < hi),
                      key=lambda n: (run[n]["abs_err"], n))
        chosen.append(band[(len(band) - 1) // 2])
    fig, ax = plt.subplots(1, 4, figsize=(7, 2.4))
    for a, n in zip(ax, chosen):
        with Image.open(Path(root) / "test" / n) as im:
            a.imshow(im.convert("RGB"))
        a.axis("off")
        a.text(0, -0.05, f"True count {run[n]['gt_count']:.0f}\n"
                         f"CSRNet {arb['CSRNet'][n]['pred_count']:.0f}\n"
                         f"CSRNet++ {run[n]['pred_count']:.0f}",
               transform=a.transAxes, va="top", color=INK, fontsize=9)
    save(fig, out, "sample_photos")
    return [{"image": n, "true": run[n]["gt_count"], "csrnet": arb["CSRNet"][n]["pred_count"],
             "csrnetpp_revised": run[n]["pred_count"]} for n in chosen]


def rounded(x):
    if isinstance(x, dict):
        return {k: rounded(v) for k, v in x.items()}
    if isinstance(x, list):
        return [rounded(v) for v in x]
    return round(float(x), 4) if isinstance(x, (float, np.floating)) else x


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="results/thesis")
    ap.add_argument("--arbeitsplatz-root", default=None, help="dataset folder, for the sample photos")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    jhu, arb = {m: load(r) for m, r in JHU.items()}, {m: load(r) for m, r in ARB.items()}
    with open(REPO / "configs/data/arbeitsplatz_test_repeats.csv", newline="") as f:
        repeats = {r["test_image"] for r in csv.DictReader(f)}
    jn, an = list(jhu["CSRNet"]), list(arb["CSRNet"])
    unseen, repeated = [n for n in an if n not in repeats], [n for n in an if n in repeats]
    small = [n for n in jn if jhu["CSRNet"][n]["gt_count"] < 300]
    large = [n for n in jn if jhu["CSRNet"][n]["gt_count"] >= 300]

    # The saved summaries and the per-image files must agree.
    for group, runs, names in ((jhu, JHU, jn), (arb, ARB, an)):
        for m, r in runs.items():
            saved = json.loads((RUNS / r / "metrics_test.json").read_text())["metrics"]
            now = summary(group[m], names)
            for k in ("mae", "rmse", "psnr", "ssim"):
                assert abs(saved[k] - now[k]) < 1e-6, (r, k, saved[k], now[k])

    def against(group, names, key="abs_err"):
        return {m: difference(group["CSRNet"], group[m], names, key) for m in group if m != "CSRNet"}

    stats = {
        "jhu": {m: summary(r, jn) for m, r in jhu.items()},
        "arbeitsplatz_all": {m: summary(r, an) for m, r in arb.items()},
        "arbeitsplatz_unseen": {m: summary(r, unseen) for m, r in arb.items()},
        "arbeitsplatz_repeated": {m: summary(r, repeated) for m, r in arb.items()},
        "differences": {
            "jhu": against(jhu, jn),
            "jhu_under_300": against(jhu, small),
            "jhu_300_or_more": against(jhu, large),
            "jhu_ssim": against(jhu, jn, "ssim"),
            "jhu_psnr": against(jhu, jn, "psnr"),
            "arbeitsplatz_all": against(arb, an),
            "arbeitsplatz_unseen": against(arb, unseen),
            "arbeitsplatz_unseen_under_300": against(arb, [n for n in unseen
                                                           if arb["CSRNet"][n]["gt_count"] < 300]),
            "arbeitsplatz_unseen_ssim": against(arb, unseen, "ssim"),
            "arbeitsplatz_unseen_psnr": against(arb, unseen, "psnr"),
            "initial_minus_revised_unseen": difference(arb["CSRNet++ (initial)"],
                                                       arb["CSRNet++ (revised)"], unseen),
        },
    }
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 9.5, "text.color": INK,
                         "font.family": "DejaVu Sans", "pdf.fonttype": 42})
    draw(stats, jhu, arb, an, unseen, out)
    if args.arbeitsplatz_root:
        stats["sample_photos"] = sample_photos(arb, unseen, args.arbeitsplatz_root, out)
    (out / "stats.json").write_text(json.dumps(rounded(stats), indent=2) + "\n")
    print(f"saved {out / 'stats.json'} and {len(list(out.glob('*.pdf')))} figures")


if __name__ == "__main__":
    main()
