"""Parameter counts of every model, compared with the thesis.

    python scripts/count_params.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from crowdcount.models import MODELS, build_model, count_parameters  # noqa: E402

THESIS = {"csrnet": "16.26M", "hybrid_csrnet": "~20M (about +4M)",
          "csrnetpp": "16.36M (+0.098M)", "mambavision_count": "not stated"}


def main():
    base = None
    print(f"{'model':15s} {'total':>10s} {'vs CSRNet':>11s}   thesis")
    for name in MODELS:
        try:
            p = count_parameters(build_model(name, pretrained=False))["total"]
        except ImportError as e:
            print(f"{name:15s} skipped ({e})")
            continue
        base = p if name == "csrnet" else base
        delta = f"{(p - base) / 1e6:+.4f}M" if base is not None else ""
        print(f"{name:15s} {p / 1e6:9.4f}M {delta:>11s}   {THESIS.get(name, '')}")
    m = build_model("csrnetpp", pretrained=False)
    parts = {k: sum(q.numel() for q in getattr(m, k).parameters())
             for k in ("cbam", "multi_scale", "output_head")}
    print("CSRNet++ new modules:", ", ".join(f"{k} {v:,}" for k, v in parts.items()),
          f"= {sum(parts.values()):,}")


if __name__ == "__main__":
    main()
