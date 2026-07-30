#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-/workspace/cirfeat}"
RUN_ROOT="${RUN_ROOT:-outputs/vast_extra_seeds_20260728}"
TARGET_STEP="${TARGET_STEP:-1120}"
LATEST_EPOCH="${LATEST_EPOCH:-1785134700}"
cd "$PROJECT_ROOT"

while [[ "$(date +%s)" -lt "$LATEST_EPOCH" ]]; do
  step3="$(
    tail -n 1 "$RUN_ROOT/training/seed3/metrics.jsonl" 2>/dev/null |
      sed -n 's/.*"step": \([0-9][0-9]*\).*/\1/p'
  )"
  step4="$(
    tail -n 1 "$RUN_ROOT/training/seed4/metrics.jsonl" 2>/dev/null |
      sed -n 's/.*"step": \([0-9][0-9]*\).*/\1/p'
  )"
  step3="${step3:-0}"
  step4="${step4:-0}"
  echo "seed3=$step3 seed4=$step4 target=$TARGET_STEP"
  if (( step3 >= TARGET_STEP && step4 >= TARGET_STEP )); then
    date -u +"%Y-%m-%dT%H:%M:%SZ" > "$RUN_ROOT/FORCE_FINALIZE_AT_10_EPOCHS"
    supervisorctl stop cirfeat-extra-seeds-after-full
    supervisorctl start cirfeat-extra-seeds-after-full
    echo "Restarted extra-seed stage in budgeted finalization mode"
    exit 0
  fi
  sleep 15
done

echo "Budgeted finalization watcher reached its deadline" >&2
exit 2
