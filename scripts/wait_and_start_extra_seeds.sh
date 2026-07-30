#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-/workspace/cirfeat}"
FULL_VALIDATION="$PROJECT_ROOT/outputs/vast_full_calibrated_v2_20260728/analysis/validation.json"
LATEST_START_EPOCH="${LATEST_START_EPOCH:-1785132000}"

while [[ "$(date +%s)" -lt "$LATEST_START_EPOCH" ]]; do
  if [[ -f "$FULL_VALIDATION" ]] && grep -q '"status": "PASS"' "$FULL_VALIDATION"; then
    supervisorctl start cirfeat-extra-seeds-after-full
    echo "Started extra-seed stage at $(date -u +%Y-%m-%dT%H:%M:%SZ)"
    exit 0
  fi
  sleep 30
done

echo "Skipped extra-seed stage because the safe latest-start deadline was reached."
