#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-/workspace/cirfeat}"
STOP_EPOCH="${STOP_EPOCH:-1785137160}"
ARCHIVE="/workspace/cirfeat_vast_session_20260728.tar.gz"

while [[ "$(date +%s)" -lt "$STOP_EPOCH" ]]; do
  remaining=$((STOP_EPOCH - $(date +%s)))
  if [[ "$remaining" -gt 30 ]]; then
    sleep 30
  else
    sleep "$remaining"
  fi
done

cd "$PROJECT_ROOT"
for program in \
  cirfeat-full-calibrated-1h \
  cirfeat-full-recovery \
  cirfeat-extra-seeds-after-full \
  cirfeat-extra-finalizer \
  cirfeat-adaptive-pretrain \
  cirfeat-adaptive-preeval \
  cirfeat-adaptive-after-extra \
  cirfeat-adaptive-full-sprint; do
  if supervisorctl status "$program" 2>/dev/null | grep -q RUNNING; then
    supervisorctl stop "$program" || true
  fi
done

supervisorctl status > vast_supervisor_final_status.txt || true
date -u +"%Y-%m-%dT%H:%M:%SZ" > vast_hard_stop_utc.txt

items=(
  src/cirfeat/models/adapters.py
  src/cirfeat/models/cirfeat.py
  src/cirfeat/evaluation.py
  scripts/run_full_calibrated_1h.sh
  scripts/recover_full_calibrated_missing.sh
  scripts/wait_and_recover_full.sh
  scripts/run_extra_seeds_after_full.sh
  scripts/finalize_extra_at_step_1120.sh
  scripts/train_adaptive_calibrator.py
  scripts/pretrain_adaptive_parallel.sh
  scripts/preeval_adaptive_parallel.sh
  scripts/run_adaptive_after_extra.sh
  scripts/run_adaptive_full_final_sprint.sh
  vast_supervisor_final_status.txt
  vast_hard_stop_utc.txt
)
for candidate in \
  outputs/vast_full_calibrated_v2_20260728 \
  outputs/vast_extra_seeds_20260728 \
  outputs/vast_adaptive_calibration_20260728 \
  outputs/vast_adaptive_full_sprint_20260728 \
  vast_full_calibrated_1h.log \
  vast_full_recovery.log \
  vast_full_recovery_watcher.log \
  vast_extra_seeds.log \
  vast_extra_finalizer.log \
  vast_adaptive_pretrain.log \
  vast_adaptive_preeval.log \
  vast_adaptive_calibration.log \
  vast_adaptive_full_sprint.log; do
  if [[ -e "$candidate" ]]; then
    items+=("$candidate")
  fi
done

tar -czf "$ARCHIVE" "${items[@]}"
sha256sum "$ARCHIVE" > "${ARCHIVE}.sha256"
touch /workspace/CIRFEAT_RESULTS_READY
echo "Results packaged at $(date -u +%Y-%m-%dT%H:%M:%SZ): $ARCHIVE"
