#!/usr/bin/env bash
# Push the logs, metrics and figures of every run to the branch
# results/training-logs. Checkpoints are too large for GitHub and stay local.
# A separate worktree is used, so the checkout that is training is not touched.
set -uo pipefail
cd "$(dirname "$0")/.."
BRANCH=${RESULTS_BRANCH:-results/training-logs}
WT="$PWD/cache/results-sync"

git fetch -q origin 2>/dev/null || { echo "sync: GitHub not reachable, will try again later"; exit 0; }
if ! git -C "$WT" status >/dev/null 2>&1; then  # missing, or damaged by a power cut
  rm -rf "$WT"; git worktree prune
  if git show-ref -q --verify "refs/heads/$BRANCH"; then git worktree add -q "$WT" "$BRANCH"
  elif git show-ref -q --verify "refs/remotes/origin/$BRANCH"; then git worktree add -q -b "$BRANCH" "$WT" "origin/$BRANCH"
  else git worktree add -q --no-track -b "$BRANCH" "$WT" origin/main; fi || exit 1
fi

for run in runs/*/; do
  name=$(basename "$run"); out="$WT/results/runs/$name"; mkdir -p "$out"
  for f in config.yaml env.json train.log history.csv train_summary.json metrics_test.json per_image_test.csv; do
    [[ -f "$run$f" ]] && cp "$run$f" "$out/"
  done
  [[ -d "${run}analysis" ]] && cp -r "${run}analysis" "$out/"
done
python scripts/progress.py > "$WT/results/progress.md"
if compgen -G "runs/*/metrics_test.json" >/dev/null; then
  python scripts/collect_results.py --runs runs --out "$WT/results" >/dev/null
fi

cd "$WT" || exit 1
git add -A results
git diff --cached --quiet || git commit -q -m "Update training results"
if git push -q -u origin "$BRANCH" 2>/dev/null; then echo "sync: results are on GitHub ($BRANCH)"
else echo "sync: push failed, will try again later"; fi
