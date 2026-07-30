#!/usr/bin/env bash
set -euo pipefail

cd /workspace/cirfeat
source /venv/main/bin/activate

RUN_ROOT=outputs/vast_checkpoint_selection
mkdir -p "$RUN_ROOT"

for seed in 1 2; do
  python scripts/run_evaluation.py \
    --methods xfeat --profile gate --device cuda --top-k 1024 \
    --inference-batch-size 16 \
    --checkpoint "outputs/vast_seed0/training/frequency_gated_seed${seed}/last.pt" \
    --output-root "$RUN_ROOT/last_seed${seed}"
done

python scripts/analyze_results.py \
  --baseline xfeat \
  --method "xfeat=outputs/vast_seed0/evaluation/baseline/xfeat_gate.csv" \
  --method "best_seed0=outputs/vast_seed0/evaluation/frequency_gated/cirfeat_frequency_gated_gate.csv" \
  --method "best_seed1=outputs/vast_seed0/evaluation/frequency_gated_seed1/cirfeat_frequency_gated_gate.csv" \
  --method "last_seed1=$RUN_ROOT/last_seed1/cirfeat_frequency_gated_gate.csv" \
  --method "best_seed2=outputs/vast_seed0/evaluation/frequency_gated_seed2/cirfeat_frequency_gated_gate.csv" \
  --method "last_seed2=$RUN_ROOT/last_seed2/cirfeat_frequency_gated_gate.csv" \
  --output-root "$RUN_ROOT/analysis"

tar -czf "${RUN_ROOT}.tar.gz" "$RUN_ROOT"
echo "Completed checkpoint selection: ${RUN_ROOT}.tar.gz"
