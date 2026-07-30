#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-/workspace/cirfeat}"
LATEST_START_EPOCH="${LATEST_START_EPOCH:-1785132900}"
cd "$PROJECT_ROOT"

while true; do
  if [[ -s outputs/vast_full_calibrated_v2_20260728/analysis/validation.json ]] &&
     grep -q '"status"[[:space:]]*:[[:space:]]*"PASS"' \
       outputs/vast_full_calibrated_v2_20260728/analysis/validation.json; then
    echo "Full run already validated; recovery not needed"
    exit 0
  fi

  state="$(supervisorctl status cirfeat-full-calibrated-1h 2>/dev/null | awk '{print $2}')"
  now="$(date +%s)"
  if [[ "$state" != "RUNNING" ]]; then
    if (( now > LATEST_START_EPOCH )); then
      echo "Too late to start full-run recovery"
      exit 2
    fi
    echo "Main full run state=$state; starting missing-shard recovery"
    supervisorctl start cirfeat-full-recovery
    exit 0
  fi
  sleep 20
done
