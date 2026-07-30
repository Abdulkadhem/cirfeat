#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-/workspace/cirfeat}"
RUN_ROOT="${RUN_ROOT:-outputs/vast_full_calibrated_v2_20260728}"
NUM_SHARDS="${NUM_SHARDS:-2}"
CPU_THREADS="${CPU_THREADS:-3}"
INFERENCE_BATCH_SIZE="${INFERENCE_BATCH_SIZE:-16}"
MAX_CONCURRENT="${MAX_CONCURRENT:-3}"
EXPECTED_ROWS=44080

cd "$PROJECT_ROOT"
if [[ -f /venv/main/bin/activate ]]; then
  source /venv/main/bin/activate
fi

export OMP_NUM_THREADS="$CPU_THREADS"
export OPENBLAS_NUM_THREADS="$CPU_THREADS"
export MKL_NUM_THREADS="$CPU_THREADS"
export NUMEXPR_NUM_THREADS="$CPU_THREADS"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

names=(baseline seed0 seed1 seed2)
checkpoints=(
  ""
  "outputs/vast_scale_calibration_20260727/checkpoints/alpha_025_seed0.pt"
  "outputs/vast_scale_calibration_20260727/checkpoints/alpha_025_seed1.pt"
  "outputs/vast_scale_calibration_20260727/checkpoints/alpha_025_seed2.pt"
)

declare -a commands=()
for model_index in "${!names[@]}"; do
  name="${names[$model_index]}"
  checkpoint="${checkpoints[$model_index]}"
  method=cirfeat_frequency_gated
  if [[ "$name" == "baseline" ]]; then
    method=xfeat
  fi
  for shard in $(seq 0 $((NUM_SHARDS - 1))); do
    output="$RUN_ROOT/$name/shard$shard"
    result="$output/${method}_full.csv"
    if [[ -s "$result" ]]; then
      echo "KEEP complete shard: $result"
      continue
    fi
    mkdir -p "$output"
    cmd=(
      python scripts/run_evaluation.py
      --methods xfeat
      --profile full
      --device cuda
      --seed 0
      --top-k 1024
      --inference-batch-size "$INFERENCE_BATCH_SIZE"
      --num-shards "$NUM_SHARDS"
      --shard-index "$shard"
      --cpu-threads "$CPU_THREADS"
      --output-root "$output"
    )
    if [[ -n "$checkpoint" ]]; then
      cmd+=(--checkpoint "$checkpoint")
    fi
    printf -v quoted '%q ' "${cmd[@]}"
    commands+=("$quoted")
    echo "QUEUE missing shard: $name/$shard"
  done
done

if [[ "${#commands[@]}" -gt 0 ]]; then
  echo "Recovering ${#commands[@]} missing shards with concurrency=$MAX_CONCURRENT"
  failed=0
  active=0
  declare -a pids=()
  for quoted in "${commands[@]}"; do
    bash -lc "$quoted" &
    pids+=("$!")
    active=$((active + 1))
    if [[ "$active" -ge "$MAX_CONCURRENT" ]]; then
      for pid in "${pids[@]}"; do
        if ! wait "$pid"; then failed=1; fi
      done
      pids=()
      active=0
    fi
  done
  for pid in "${pids[@]}"; do
    if ! wait "$pid"; then failed=1; fi
  done
  if [[ "$failed" -ne 0 ]]; then
    echo "A recovery shard failed" >&2
    exit 3
  fi
fi

for model_index in "${!names[@]}"; do
  name="${names[$model_index]}"
  method=cirfeat_frequency_gated
  if [[ "$name" == "baseline" ]]; then
    method=xfeat
  fi
  python scripts/merge_evaluation_shards.py \
    --inputs "$RUN_ROOT/$name"/shard*/"${method}_full.csv" \
    --output "$RUN_ROOT/$name/${method}_full.csv"
done

python scripts/validate_full_calibrated_run.py \
  --baseline "$RUN_ROOT/baseline/xfeat_full.csv" \
  --candidate "$RUN_ROOT/seed0/cirfeat_frequency_gated_full.csv" \
  --candidate "$RUN_ROOT/seed1/cirfeat_frequency_gated_full.csv" \
  --candidate "$RUN_ROOT/seed2/cirfeat_frequency_gated_full.csv" \
  --expected-rows "$EXPECTED_ROWS" \
  --output "$RUN_ROOT/analysis/validation.json"

date -u +"%Y-%m-%dT%H:%M:%SZ" > "$RUN_ROOT/recovery_completed_utc.txt"
find "$RUN_ROOT" -type f ! -name SHA256SUMS -print0 \
  | sort -z \
  | xargs -0 sha256sum > "$RUN_ROOT/SHA256SUMS"
tar -czf "${RUN_ROOT}.tar.gz" "$RUN_ROOT"
sha256sum "${RUN_ROOT}.tar.gz" > "${RUN_ROOT}.tar.gz.sha256"
echo "PASS: full calibrated recovery completed"
