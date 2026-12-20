"""Find test images that also appear in the training split.

    python scripts/find_repeats.py --dataset arbeitsplatz --root data/arbeitsplatz
    python scripts/find_repeats.py --dataset jhu --root data/jhu_crowd_v2.0

Every image is reduced to a 24x24 greyscale thumbnail with zero mean and unit
length. Two images count as the same photo when the product of their
thumbnails is above --threshold, so colour, greyscale, resized and mirrored
copies are all found. Foggy or very plain photos can match by mistake, so look
at the pairs when the similarities show no clear gap. The pairs are written to
configs/data/<dataset>_test_repeats.csv, which scripts/collect_results.py uses
to report the unseen test images separately.
"""

from __future__ import annotations

import argparse
import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from crowdcount.data import build_dataset  # noqa: E402

SIZE = 24


def thumbnail(path) -> np.ndarray:
    with Image.open(path) as im:
        im.draft("L", (256, 256))  # faster decoding of large JPEG files
        a = np.asarray(im.convert("L").resize((SIZE, SIZE), Image.BOX), dtype=np.float32).ravel()
    a = a - a.mean()
    return a / (np.linalg.norm(a) + 1e-6)


def best_matches(a: np.ndarray, b: np.ndarray):
    """For each row of ``a``: the highest similarity in ``b`` (also mirrored) and its index."""
    mirrored = a.reshape(-1, SIZE, SIZE)[:, :, ::-1].reshape(len(a), -1)
    sim = np.maximum(a @ b.T, mirrored @ b.T)
    return sim.max(axis=1), sim.argmax(axis=1)


def find_repeats(test_paths, train_paths, threshold=0.95, workers=2):
    """Return ([(test index, train index, similarity)], highest similarity below the threshold)."""
    with ProcessPoolExecutor(workers) as ex:
        test = np.stack(list(ex.map(thumbnail, test_paths, chunksize=16)))
        train = np.stack(list(ex.map(thumbnail, train_paths, chunksize=16)))
    best, index = best_matches(test, train)
    pairs = [(i, int(index[i]), float(best[i])) for i in np.flatnonzero(best > threshold)]
    rest = best[best <= threshold]
    return pairs, float(rest.max()) if len(rest) else None


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, choices=["arbeitsplatz", "jhu"])
    ap.add_argument("--root", required=True)
    ap.add_argument("--threshold", type=float, default=0.95)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    test = build_dataset(args.dataset, args.root, "test").samples
    train = build_dataset(args.dataset, args.root, "train").samples
    pairs, rest = find_repeats([s["path"] for s in test], [s["path"] for s in train],
                               args.threshold, args.workers)
    out = Path(args.out or REPO / f"configs/data/{args.dataset}_test_repeats.csv")
    with open(out, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["test_image", "train_image", "similarity"])
        for i, j, s in pairs:
            w.writerow([test[i]["name"], train[j]["name"], f"{s:.4f}"])
    print(f"{args.dataset}: {len(pairs)} of {len(test)} test images are also in train")
    if pairs:
        print(f"lowest similarity among the repeats: {min(p[2] for p in pairs):.4f}")
    if rest is not None:
        print(f"highest similarity among the other test images: {rest:.4f}")
    print(f"saved {out}")


if __name__ == "__main__":
    main()
