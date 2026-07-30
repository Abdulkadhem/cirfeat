#!/usr/bin/env bash
set -euo pipefail

cd /workspace/cirfeat
source /venv/main/bin/activate

RUN_ROOT=outputs/vast_improvements
selected=dynamic
method=cirfeat_frequency_gated

for seed in 1 2; do
  python scripts/run_evaluation.py \
    --methods xfeat --profile gate --device cuda --top-k 1024 \
    --inference-batch-size 16 \
    --checkpoint "$RUN_ROOT/training/${selected}_seed${seed}/best.pt" \
    --output-root "$RUN_ROOT/evaluation/${selected}_seed${seed}"
done

python scripts/analyze_results.py \
  --baseline xfeat \
  --method "xfeat=$RUN_ROOT/evaluation/baseline/xfeat_gate.csv" \
  --method "dynamic_seed0=$RUN_ROOT/evaluation/dynamic_seed0/${method}_gate.csv" \
  --method "dynamic_seed1=$RUN_ROOT/evaluation/dynamic_seed1/${method}_gate.csv" \
  --method "dynamic_seed2=$RUN_ROOT/evaluation/dynamic_seed2/${method}_gate.csv" \
  --output-root "$RUN_ROOT/dynamic_stability_analysis"

tar -czf outputs/vast_improvements_gate.tar.gz "$RUN_ROOT"
echo "Completed dynamic seed evaluation: outputs/vast_improvements_gate.tar.gz"
