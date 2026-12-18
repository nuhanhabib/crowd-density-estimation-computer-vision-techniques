#!/usr/bin/env bash
# One training session: continue the experiments where they stopped, push the
# results to GitHub and back up the checkpoints. It can be stopped at any
# moment (Ctrl+C, closing the window, a power cut); at most the epoch in
# progress is lost. Run it again to continue.
#
#   bash scripts/session.sh
#   BACKUP_DIR=/mnt/d/thesis_backup bash scripts/session.sh   # also copy checkpoints there
set -uo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
mkdir -p runs
exec 9>runs/.session.lock
flock -n 9 || { echo "Training is already running in another window."; exit 0; }

backup() {  # newest checkpoints, copied in two steps so a copy is never half written
  [[ -n "${BACKUP_DIR:-}" ]] || return 0
  local f to
  for f in runs/*/last.pt runs/*/best.pt; do
    [[ -f "$f" ]] || continue
    to="$BACKUP_DIR/$f"
    if [[ ! -f "$to" || "$f" -nt "$to" ]]; then
      mkdir -p "$(dirname "$to")" && cp -p "$f" "$to.tmp" && mv "$to.tmp" "$to" \
        || echo "backup: could not copy $f"
    fi
  done
}
save() { backup; bash scripts/sync_results.sh; }

echo "=== Progress so far"; python scripts/progress.py; echo
save
( while sleep "${SYNC_SECONDS:-1800}"; do save; done ) 9>&- & helper=$!
trap 'kill $helper 2>/dev/null' EXIT

bash scripts/run_all.sh 2>&1 | tee -a runs/run_all.log
status=${PIPESTATUS[0]}
kill $helper 2>/dev/null; wait $helper 2>/dev/null
save
echo; echo "=== Progress"; python scripts/progress.py
if [[ $status -eq 0 ]]; then echo "All experiments are finished."
else echo "Training stopped (code $status). Start it again to continue."; fi
exit "$status"
