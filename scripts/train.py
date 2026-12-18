"""Train a model from a YAML config.

    python scripts/train.py configs/arbeitsplatz/csrnetpp_final.yaml
    python scripts/train.py configs/arbeitsplatz/csrnetpp_final.yaml --set train.epochs=1
    python scripts/train.py <config> --resume runs/<name>/last.pt
    python scripts/train.py <config> --run-dir runs/<name> --resume auto   # start or continue

Outputs go to runs/<config name>/ (config, environment, log, history.csv,
best.pt chosen on the validation split, last.pt).
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from crowdcount.engine import Trainer  # noqa: E402
from crowdcount.utils import load_config  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                    help="override config values, e.g. train.epochs=1 data.root=/data/x")
    ap.add_argument("--run-dir", default=None)
    ap.add_argument("--resume", default=None,
                    help="checkpoint to continue from, or 'auto' for the newest in the run folder")
    args = ap.parse_args()

    cfg = load_config(args.config, args.set)
    name = cfg.get("name", Path(args.config).stem)
    run_dir = args.run_dir
    if run_dir is None:
        run_dir = Path("runs") / name
        if run_dir.exists() and not args.resume:
            run_dir = Path("runs") / f"{name}_{datetime.now():%Y%m%d_%H%M%S}"
    Trainer(cfg, run_dir, resume=args.resume).fit()


if __name__ == "__main__":
    main()
