#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-/workspace/cirfeat}"
MODE_FILE="$PROJECT_ROOT/.vast_job_mode"
LOG_FILE="$PROJECT_ROOT/vast_job.log"

if [[ -f /venv/main/bin/activate ]]; then
  source /venv/main/bin/activate
fi
cd "$PROJECT_ROOT"

mode="$(tr -d '\r\n' < "$MODE_FILE")"
case "$mode" in
  bootstrap)
    bash scripts/vast_bootstrap.sh "$PROJECT_ROOT" 2>&1 | tee -a "$LOG_FILE"
    ;;
  preflight)
    MAX_STEPS=20 RUN_ROOT=outputs/vast_preflight \
      bash scripts/run_vast_experiments.sh 2>&1 | tee -a "$LOG_FILE"
    ;;
  full)
    bash scripts/run_vast_experiments.sh 2>&1 | tee -a "$LOG_FILE"
    ;;
  improve)
    RUN_ROOT=outputs/vast_improvements WORKERS=6 \
      bash scripts/run_vast_improvements.sh 2>&1 | tee -a "$LOG_FILE"
    ;;
  improve_preflight)
    MAX_STEPS=20 RUN_ROOT=outputs/vast_improvements_preflight \
      RUN_FULL=0 PREFLIGHT_ONLY=1 WORKERS=6 \
      bash scripts/run_vast_improvements.sh 2>&1 | tee -a "$LOG_FILE"
    ;;
  improve_resume)
    bash scripts/resume_vast_improvements.sh 2>&1 | tee -a "$LOG_FILE"
    ;;
  checkpoint_select)
    bash scripts/run_checkpoint_selection.sh 2>&1 | tee -a "$LOG_FILE"
    ;;
  full_champion)
    bash scripts/run_full_champion.sh 2>&1 | tee -a "$LOG_FILE"
    ;;
  *)
    echo "Unknown Vast job mode: $mode" | tee -a "$LOG_FILE"
    exit 2
    ;;
esac
