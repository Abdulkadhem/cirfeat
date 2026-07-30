#!/usr/bin/env bash
set -euo pipefail

cd /workspace/cirfeat
source /venv/main/bin/activate

export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
export MKL_NUM_THREADS=2
export NUMEXPR_NUM_THREADS=2

RUN_ROOT=outputs/vast_scale_calibration_20260727
BASELINE=outputs/vast_full_sharded/baseline/xfeat_full_gate.csv
NUM_SHARDS=3
ALPHAS=(0.25 0.50 0.75 1.00)
ALPHA_TAGS=(025 050 075 100)
SOURCES=(
  outputs/vast_seed0/training/frequency_gated_seed0/best.pt
  outputs/vast_seed0/training/frequency_gated_seed1/best.pt
  outputs/vast_seed0/training/frequency_gated_seed2/best.pt
)

mkdir -p "$RUN_ROOT/checkpoints" "$RUN_ROOT/evaluation" "$RUN_ROOT/analysis"
if [[ ! -f "$BASELINE" ]]; then
  echo "Missing cached baseline: $BASELINE" >&2
  exit 2
fi

for alpha_index in "${!ALPHAS[@]}"; do
  alpha="${ALPHAS[$alpha_index]}"
  tag="${ALPHA_TAGS[$alpha_index]}"
  for seed in 0 1 2; do
    destination="$RUN_ROOT/checkpoints/alpha_${tag}_seed${seed}.pt"
    if [[ "$tag" == "100" ]]; then
      cp "${SOURCES[$seed]}" "$destination"
    else
      python scripts/make_scaled_checkpoints.py \
        --source "${SOURCES[$seed]}" \
        --destination "$destination" \
        --alpha "$alpha"
    fi
  done
done

nvidia-smi \
  --query-gpu=timestamp,utilization.gpu,memory.used,power.draw,temperature.gpu \
  --format=csv -l 10 > "$RUN_ROOT/telemetry.csv" &
MONITOR_PID=$!
trap 'kill "$MONITOR_PID" 2>/dev/null || true' EXIT

# Three new alpha values x three seeds x three shards. Run in three
# nine-process waves to stay below the measured 24 GB VRAM ceiling.
for tag in 025 050 075; do
  pids=()
  for seed in 0 1 2; do
    for shard in $(seq 0 $((NUM_SHARDS - 1))); do
      output="$RUN_ROOT/evaluation/alpha_${tag}/seed${seed}/shard${shard}"
      mkdir -p "$output"
      python scripts/run_evaluation.py \
        --methods xfeat \
        --profile full_gate \
        --device cuda \
        --checkpoint "$RUN_ROOT/checkpoints/alpha_${tag}_seed${seed}.pt" \
        --top-k 1024 \
        --inference-batch-size 32 \
        --num-shards "$NUM_SHARDS" \
        --shard-index "$shard" \
        --cpu-threads 2 \
        --output-root "$output" &
      pids+=("$!")
    done
  done
  for pid in "${pids[@]}"; do
    wait "$pid"
  done
done

# Alpha=1 is already available as the original three-seed full-gate result.
for seed in 0 1 2; do
  source_csv="outputs/vast_full_sharded/seed${seed}/cirfeat_frequency_gated_full_gate.csv"
  output_dir="$RUN_ROOT/evaluation/alpha_100/seed${seed}"
  mkdir -p "$output_dir"
  cp "$source_csv" "$output_dir/cirfeat_frequency_gated_full_gate.csv"
done

for tag in 025 050 075; do
  for seed in 0 1 2; do
    python scripts/merge_evaluation_shards.py \
      --inputs "$RUN_ROOT/evaluation/alpha_${tag}/seed${seed}"/shard*/cirfeat_frequency_gated_full_gate.csv \
      --output "$RUN_ROOT/evaluation/alpha_${tag}/seed${seed}/cirfeat_frequency_gated_full_gate.csv"
  done
done

candidate_args=()
for alpha_index in "${!ALPHAS[@]}"; do
  alpha="${ALPHAS[$alpha_index]}"
  tag="${ALPHA_TAGS[$alpha_index]}"
  candidate_args+=(
    --candidate
    "$alpha=$RUN_ROOT/evaluation/alpha_${tag}/seed0/cirfeat_frequency_gated_full_gate.csv,$RUN_ROOT/evaluation/alpha_${tag}/seed1/cirfeat_frequency_gated_full_gate.csv,$RUN_ROOT/evaluation/alpha_${tag}/seed2/cirfeat_frequency_gated_full_gate.csv"
  )
done

python scripts/analyze_scale_calibration.py \
  --baseline "$BASELINE" \
  "${candidate_args[@]}" \
  --output "$RUN_ROOT/analysis/calibration_and_holdout.json"

kill "$MONITOR_PID" 2>/dev/null || true
trap - EXIT
find "$RUN_ROOT" -type f ! -name SHA256SUMS -print0 \
  | sort -z \
  | xargs -0 sha256sum > "$RUN_ROOT/SHA256SUMS"
tar -C outputs -czf outputs/vast_scale_calibration_20260727.tar.gz \
  "$(basename "$RUN_ROOT")"
sha256sum outputs/vast_scale_calibration_20260727.tar.gz \
  > outputs/vast_scale_calibration_20260727.tar.gz.sha256
echo "Completed residual-scale calibration."
