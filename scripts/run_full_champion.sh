#!/usr/bin/env bash
set -euo pipefail

cd /workspace/cirfeat
source /venv/main/bin/activate

RUN_ROOT=outputs/vast_full_champion
mkdir -p "$RUN_ROOT"

python scripts/run_evaluation.py \
  --methods xfeat --profile full_gate --device cuda --top-k 1024 \
  --inference-batch-size 32 \
  --output-root "$RUN_ROOT/baseline" &
baseline_pid="$!"

python scripts/run_evaluation.py \
  --methods xfeat --profile full_gate --device cuda --top-k 1024 \
  --inference-batch-size 32 \
  --checkpoint outputs/vast_seed0/training/frequency_gated_seed0/best.pt \
  --output-root "$RUN_ROOT/champion" &
champion_pid="$!"

wait "$baseline_pid"
wait "$champion_pid"

python scripts/analyze_results.py \
  --baseline xfeat \
  --method "xfeat=$RUN_ROOT/baseline/xfeat_full_gate.csv" \
  --method "frequency_gated=$RUN_ROOT/champion/cirfeat_frequency_gated_full_gate.csv" \
  --output-root "$RUN_ROOT/analysis"

tar -czf "${RUN_ROOT}.tar.gz" "$RUN_ROOT"
echo "Completed full champion evaluation: ${RUN_ROOT}.tar.gz"
