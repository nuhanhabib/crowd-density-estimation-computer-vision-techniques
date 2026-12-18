#!/usr/bin/env bash
# Reproduce every thesis experiment in the recommended order, then build the
# results table. Run inside tmux:   tmux new -s thesis 'bash scripts/run_all.sh'
#
#   ARB=data/arbeitsplatz JHU=data/jhu_crowd_v2.0 bash scripts/run_all.sh
#   ONLY="arbeitsplatz/csrnetpp_final" bash scripts/run_all.sh   # a subset
#
# Each run is skipped if runs/<name>/metrics_test.json already exists, so the
# script can simply be started again after an interruption (unfinished runs
# continue from their last.pt).
set -euo pipefail
cd "$(dirname "$0")/.."
ARB=${ARB:-data/arbeitsplatz}
JHU=${JHU:-data/jhu_crowd_v2.0}
ORDER=${ONLY:-"arbeitsplatz/csrnetpp_final arbeitsplatz/csrnet_baseline arbeitsplatz/hybrid_csrnet arbeitsplatz/csrnetpp_l1_ssim_count jhu/csrnetpp jhu/csrnet_baseline jhu/mambavision_count"}

python scripts/check_data.py --dataset arbeitsplatz --root "$ARB" --limit 50
[[ -d "$JHU" ]] && python scripts/check_data.py --dataset jhu --root "$JHU" --limit 50 --cache-dir cache/jhu

for exp in $ORDER; do
  cfg="configs/$exp.yaml"
  name=$(python -c "import sys,yaml;sys.path.insert(0,'.');from crowdcount.utils import load_config;print(load_config('$cfg')['name'])")
  root=$ARB; [[ $exp == jhu/* ]] && root=$JHU
  run="runs/$name"
  if [[ -f "$run/metrics_test.json" ]]; then echo "== $name: done, skipping"; continue; fi
  if [[ $exp == jhu/* && ! -d "$JHU" ]]; then echo "== $name: no JHU data, skipping"; continue; fi
  echo "== $name"
  if [[ -f "$run/last.pt" ]]; then
    python scripts/train.py "$cfg" --run-dir "$run" --resume "$run/last.pt" --set data.root="$root"
  else
    python scripts/train.py "$cfg" --run-dir "$run" --set data.root="$root"
  fi
  python scripts/eval.py --checkpoint "$run/best.pt" --split test --set data.root="$root"
  python scripts/analyze.py --per-image "$run/per_image_test.csv" \
    $([[ $exp == jhu/* ]] && echo "--bins 0 50 200 500 1000 3000")
done

python scripts/collect_results.py --runs runs --out results
