#!/usr/bin/env bash
set -euo pipefail

cd "${PROJECT_ROOT:-/workspace/cirfeat}"
source /venv/main/bin/activate

FULL_ROOT="${FULL_ROOT:-outputs/vast_full_calibrated_v2_20260728}"
EXTRA_ROOT="${EXTRA_ROOT:-outputs/vast_extra_seeds_20260728}"
RUN_ROOT="${RUN_ROOT:-outputs/vast_adaptive_calibration_20260728}"
NUM_SHARDS="${NUM_SHARDS:-2}"

test -s "$RUN_ROOT/training/best.pt"
mkdir -p "$EXTRA_ROOT/evaluation/baseline" "$RUN_ROOT/evaluation"
if [[ ! -s "$EXTRA_ROOT/evaluation/baseline/xfeat_full_gate_v2.csv" ]]; then
  python scripts/extract_full_gate_from_full.py \
    --input "$FULL_ROOT/baseline/xfeat_full.csv" \
    --output "$EXTRA_ROOT/evaluation/baseline/xfeat_full_gate_v2.csv"
fi

date -u +"%Y-%m-%dT%H:%M:%SZ" > "$RUN_ROOT/preeval_started_utc.txt"
pids=()
for shard in $(seq 0 $((NUM_SHARDS - 1))); do
  output="$RUN_ROOT/evaluation/shard${shard}"
  result="$output/cirfeat_frequency_gated_adaptive_full_gate.csv"
  mkdir -p "$output"
  if [[ -s "$result" ]]; then
    echo "KEEP completed adaptive evaluation shard: $result"
    continue
  fi
  python scripts/run_evaluation.py \
    --methods xfeat \
    --profile full_gate \
    --device cuda \
    --seed 0 \
    --checkpoint "$RUN_ROOT/training/best.pt" \
    --top-k 1024 \
    --inference-batch-size 16 \
    --num-shards "$NUM_SHARDS" \
    --shard-index "$shard" \
    --cpu-threads 2 \
    --output-root "$output" &
  pids+=("$!")
done
failed=0
for pid in "${pids[@]}"; do
  if ! wait "$pid"; then failed=1; fi
done
if [[ "$failed" -ne 0 ]]; then
  echo "Adaptive pre-evaluation shard failed" >&2
  exit 3
fi
date -u +"%Y-%m-%dT%H:%M:%SZ" > "$RUN_ROOT/preeval_completed_utc.txt"
echo "PASS: adaptive pre-evaluation shards completed"
