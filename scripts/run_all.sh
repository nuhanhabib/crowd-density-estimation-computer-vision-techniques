#!/usr/bin/env bash
# Reproduce every thesis experiment in the recommended order, then build the
# results table. For short sessions on a PC that can lose power at any time,
# use scripts/session.sh, which calls this script.
#
#   ARB=data/arbeitsplatz JHU=data/jhu_crowd_v2.0 bash scripts/run_all.sh
#   ONLY="arbeitsplatz/csrnetpp_final" bash scripts/run_all.sh   # a subset
#
# It can be stopped at any moment and started again: finished runs are skipped
# and an unfinished run continues after its last completed epoch.
set -euo pipefail
cd "$(dirname "$0")/.."
ARB=${ARB:-data/arbeitsplatz}
JHU=${JHU:-data/jhu_crowd_v2.0}
ORDER=${ONLY:-"arbeitsplatz/csrnetpp_final arbeitsplatz/csrnet_baseline arbeitsplatz/hybrid_csrnet arbeitsplatz/csrnetpp_l1_ssim_count jhu/csrnetpp jhu/csrnet_baseline jhu/mambavision_count"}

mkdir -p runs
if [[ ! -f runs/.data_checked ]]; then  # once is enough
  python scripts/check_data.py --dataset arbeitsplatz --root "$ARB" --limit 50
  [[ -d "$JHU" ]] && python scripts/check_data.py --dataset jhu --root "$JHU" --limit 50 --cache-dir cache/jhu
  touch runs/.data_checked
fi

for exp in $ORDER; do
  cfg="configs/$exp.yaml"
  name=$(python -c "import sys;sys.path.insert(0,'.');from crowdcount.utils import load_config;print(load_config('$cfg')['name'])")
  root=$ARB; [[ $exp == jhu/* ]] && root=$JHU
  run="runs/$name"
  if [[ $exp == jhu/* && ! -d "$JHU" ]]; then echo "== $name: no JHU data, skipping"; continue; fi
  if [[ ! -f "$run/metrics_test.json" ]]; then
    echo "== $name"
    python scripts/train.py "$cfg" --run-dir "$run" --resume auto --set data.root="$root"
    python scripts/eval.py --checkpoint "$run/best.pt" --split test --set data.root="$root"
  else
    echo "== $name: done, skipping"
  fi
  if [[ ! -f "$run/analysis/analysis.json" ]]; then
    python scripts/analyze.py --per-image "$run/per_image_test.csv" \
      $([[ $exp == jhu/* ]] && echo "--bins 0 50 200 500 1000 3000")
  fi
done

python scripts/collect_results.py --runs runs --out results
