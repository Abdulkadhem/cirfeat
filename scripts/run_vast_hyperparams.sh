#!/usr/bin/env bash
set -euo pipefail

cd /workspace/cirfeat
source /venv/main/bin/activate

RUN_ROOT=outputs/vast_hyperparams
mkdir -p "$RUN_ROOT/training"

train_one() {
  local name="$1"
  python scripts/train_adapter.py \
    --config "configs/train_frequency_gated_${name}.yaml" \
    --device cuda \
    --data-root data/coco/val2017 \
    --output-directory "$RUN_ROOT/training/${name}_seed0" \
    --batch-size 32 \
    --workers 6 \
    --seed 0
}

train_one lr3e4 &
pid_lr="$!"
train_one w64 &
pid_w64="$!"
wait "$pid_lr"
wait "$pid_w64"

for name in lr3e4 w64; do
  python scripts/run_evaluation.py \
    --methods xfeat --profile gate --device cuda --top-k 1024 \
    --inference-batch-size 16 \
    --checkpoint "$RUN_ROOT/training/${name}_seed0/best.pt" \
    --output-root "$RUN_ROOT/evaluation/${name}_seed0"
done

python scripts/analyze_results.py \
  --baseline xfeat \
  --method "xfeat=outputs/vast_improvements/evaluation/baseline/xfeat_gate.csv" \
  --method "lr3e4=$RUN_ROOT/evaluation/lr3e4_seed0/cirfeat_frequency_gated_gate.csv" \
  --method "w64=$RUN_ROOT/evaluation/w64_seed0/cirfeat_frequency_gated_gate.csv" \
  --output-root "$RUN_ROOT/analysis"

tar -czf "${RUN_ROOT}.tar.gz" "$RUN_ROOT"
echo "Completed hyperparameter round. Results archive: ${RUN_ROOT}.tar.gz"
