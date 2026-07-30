#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-/workspace/cirfeat}"
VALIDATION="$PROJECT_ROOT/outputs/vast_extra_seeds_20260728/analysis/validation.json"
LATEST_START_EPOCH="${LATEST_START_EPOCH:-1785133500}"

while [[ "$(date +%s)" -lt "$LATEST_START_EPOCH" ]]; do
  if [[ -f "$VALIDATION" ]] && grep -q '"status": "PASS"' "$VALIDATION"; then
    preeval_state="$(
      supervisorctl status cirfeat-adaptive-preeval 2>/dev/null |
        awk '{print $2}'
    )"
    if [[ "$preeval_state" == "RUNNING" ]]; then
      sleep 20
      continue
    fi
    supervisorctl start cirfeat-adaptive-after-extra
    echo "Started adaptive stage at $(date -u +%Y-%m-%dT%H:%M:%SZ)"
    exit 0
  fi
  sleep 30
done

echo "Skipped adaptive stage because the safe latest-start deadline was reached."
