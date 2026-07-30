#!/usr/bin/env bash
set -euo pipefail

cd /workspace/cirfeat
source /venv/main/bin/activate

RUN_ROOT=outputs/vast_full_additional_seeds
mkdir -p "$RUN_ROOT"

pids=()
for seed in 1 2; do
  python scripts/run_evaluation.py \
    --methods xfeat --profile full_gate --device cuda --top-k 1024 \
    --inference-batch-size 32 \
    --checkpoint "outputs/vast_seed0/training/frequency_gated_seed${seed}/best.pt" \
    --output-root "$RUN_ROOT/seed${seed}" &
  pids+=("$!")
done

for pid in "${pids[@]}"; do
  wait "$pid"
done

tar -czf "${RUN_ROOT}.tar.gz" "$RUN_ROOT"
echo "Completed additional full-gate seeds: ${RUN_ROOT}.tar.gz"
