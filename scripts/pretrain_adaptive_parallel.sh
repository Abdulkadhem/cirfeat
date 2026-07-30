#!/usr/bin/env bash
set -euo pipefail

cd "${PROJECT_ROOT:-/workspace/cirfeat}"
source /venv/main/bin/activate

RUN_ROOT="${RUN_ROOT:-outputs/vast_adaptive_calibration_20260728}"
SOURCE="${SOURCE:-outputs/vast_scale_calibration_20260727/checkpoints/alpha_025_seed0.pt}"
mkdir -p "$RUN_ROOT"/{training,evaluation,analysis}
date -u +"%Y-%m-%dT%H:%M:%SZ" > "$RUN_ROOT/pretrain_started_utc.txt"

python scripts/train_adaptive_calibrator.py \
  --source "$SOURCE" \
  --data-root data/coco/val2017 \
  --output-dir "$RUN_ROOT/training" \
  --device cuda \
  --seed 5 \
  --max-steps 800 \
  --batch-size 32 \
  --workers 8 \
  --validation-batches 8

date -u +"%Y-%m-%dT%H:%M:%SZ" > "$RUN_ROOT/pretrain_completed_utc.txt"
test -s "$RUN_ROOT/training/best.pt"
echo "PASS: adaptive pretraining completed in parallel"
