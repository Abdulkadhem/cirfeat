#!/usr/bin/env bash
set -euo pipefail

cd /workspace/cirfeat
source /venv/main/bin/activate

export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
export MKL_NUM_THREADS=2
export NUMEXPR_NUM_THREADS=2

SCALE_ROOT=outputs/vast_scale_calibration_20260727
SCALE_JSON="$SCALE_ROOT/analysis/calibration_and_holdout.json"
RUN_ROOT=outputs/vast_noise_curve_20260727
NUM_SHARDS=3
mkdir -p "$RUN_ROOT"

selected_alpha="$(
  python -c "import json; print(json.load(open('$SCALE_JSON'))['selected_alpha'])"
)"
case "$selected_alpha" in
  0.25) tag=025 ;;
  0.5) tag=050 ;;
  0.75) tag=075 ;;
  1.0) tag=100 ;;
  *) echo "Unexpected selected alpha: $selected_alpha" >&2; exit 2 ;;
esac
printf '%s\n' "$selected_alpha" > "$RUN_ROOT/selected_alpha.txt"

names=(baseline seed0 seed1 seed2)
checkpoints=(
  ""
  "$SCALE_ROOT/checkpoints/alpha_${tag}_seed0.pt"
  "$SCALE_ROOT/checkpoints/alpha_${tag}_seed1.pt"
  "$SCALE_ROOT/checkpoints/alpha_${tag}_seed2.pt"
)

pids=()
for model_index in "${!names[@]}"; do
  name="${names[$model_index]}"
  checkpoint="${checkpoints[$model_index]}"
  for shard in $(seq 0 $((NUM_SHARDS - 1))); do
    output="$RUN_ROOT/$name/shard$shard"
    mkdir -p "$output"
    command=(
      python scripts/run_evaluation.py
      --methods xfeat
      --profile noise_curve
      --device cuda
      --top-k 1024
      --inference-batch-size 32
      --num-shards "$NUM_SHARDS"
      --shard-index "$shard"
      --cpu-threads 2
      --output-root "$output"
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

for name in "${names[@]}"; do
  method=cirfeat_frequency_gated
  if [[ "$name" == "baseline" ]]; then
    method=xfeat
  fi
  python scripts/merge_evaluation_shards.py \
    --inputs "$RUN_ROOT/$name"/shard*/"${method}_noise_curve.csv" \
    --output "$RUN_ROOT/$name/${method}_noise_curve.csv"
done

python scripts/analyze_multiseed_full.py \
  --baseline "$RUN_ROOT/baseline/xfeat_noise_curve.csv" \
  --seeds \
    "$RUN_ROOT/seed0/cirfeat_frequency_gated_noise_curve.csv" \
    "$RUN_ROOT/seed1/cirfeat_frequency_gated_noise_curve.csv" \
    "$RUN_ROOT/seed2/cirfeat_frequency_gated_noise_curve.csv" \
  --exclude-sequences-json "$SCALE_JSON" \
  --output "$RUN_ROOT/noise_curve_holdout.json"

find "$RUN_ROOT" -type f ! -name SHA256SUMS -print0 \
  | sort -z \
  | xargs -0 sha256sum > "$RUN_ROOT/SHA256SUMS"
tar -C outputs -czf outputs/vast_noise_curve_20260727.tar.gz \
  "$(basename "$RUN_ROOT")"
sha256sum outputs/vast_noise_curve_20260727.tar.gz \
  > outputs/vast_noise_curve_20260727.tar.gz.sha256
echo "Completed sealed multi-severity noise confirmation."
