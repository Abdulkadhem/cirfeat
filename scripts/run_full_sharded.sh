#!/usr/bin/env bash
set -euo pipefail

cd /workspace/cirfeat
source /venv/main/bin/activate

export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
export MKL_NUM_THREADS=2
export NUMEXPR_NUM_THREADS=2

RUN_ROOT=outputs/vast_full_sharded
NUM_SHARDS=3
mkdir -p "$RUN_ROOT"

names=(baseline seed0 seed1 seed2)
checkpoints=(
  ""
  "outputs/vast_seed0/training/frequency_gated_seed0/best.pt"
  "outputs/vast_seed0/training/frequency_gated_seed1/best.pt"
  "outputs/vast_seed0/training/frequency_gated_seed2/best.pt"
)

pids=()
for model_index in "${!names[@]}"; do
  name="${names[$model_index]}"
  checkpoint="${checkpoints[$model_index]}"
  for shard in $(seq 0 $((NUM_SHARDS - 1))); do
    command=(
      python scripts/run_evaluation.py
      --methods xfeat
      --profile full_gate
      --device cuda
      --top-k 1024
      --inference-batch-size 32
      --num-shards "$NUM_SHARDS"
      --shard-index "$shard"
      --cpu-threads 2
      --output-root "$RUN_ROOT/$name/shard$shard"
    )
    if [[ -n "$checkpoint" ]]; then
      command+=(--checkpoint "$checkpoint")
    fi
    "${command[@]}" &
    pids+=("$!")
  done
done

for pid in "${pids[@]}"; do
  wait "$pid"
done

for model_index in "${!names[@]}"; do
  name="${names[$model_index]}"
  method=cirfeat_frequency_gated
  if [[ "$name" == "baseline" ]]; then
    method=xfeat
  fi
  python scripts/merge_evaluation_shards.py \
    --inputs "$RUN_ROOT/$name"/shard*/"${method}_full_gate.csv" \
    --output "$RUN_ROOT/$name/${method}_full_gate.csv"
done

python scripts/analyze_results.py \
  --baseline xfeat \
  --method "xfeat=$RUN_ROOT/baseline/xfeat_full_gate.csv" \
  --method "seed0=$RUN_ROOT/seed0/cirfeat_frequency_gated_full_gate.csv" \
  --method "seed1=$RUN_ROOT/seed1/cirfeat_frequency_gated_full_gate.csv" \
  --method "seed2=$RUN_ROOT/seed2/cirfeat_frequency_gated_full_gate.csv" \
  --output-root "$RUN_ROOT/analysis"

tar -czf "${RUN_ROOT}.tar.gz" "$RUN_ROOT"
echo "Completed sharded full-gate evaluation: ${RUN_ROOT}.tar.gz"
