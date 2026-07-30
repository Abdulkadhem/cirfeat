#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-/workspace/cirfeat}"
RUN_ROOT="${RUN_ROOT:-outputs/vast_full_calibrated_v2_20260728}"
NUM_SHARDS="${NUM_SHARDS:-3}"
CPU_THREADS="${CPU_THREADS:-2}"
INFERENCE_BATCH_SIZE="${INFERENCE_BATCH_SIZE:-16}"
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

python - <<'PY'
import os
from pathlib import Path
import torch

if not torch.cuda.is_available():
    raise SystemExit("CUDA is unavailable")
if "cirfeat-eval-seed-v2" not in Path("src/cirfeat/evaluation.py").read_text():
    raise SystemExit("profile-order-independent seeding patch is missing")
checkpoints = [
    Path(f"outputs/vast_scale_calibration_20260727/checkpoints/alpha_025_seed{s}.pt")
    for s in range(3)
]
missing = [str(path) for path in checkpoints if not path.is_file()]
if missing:
    raise SystemExit(f"missing checkpoints: {missing}")
sequences = [path for path in Path("data/hpatches").iterdir() if path.is_dir()]
if len(sequences) != 116:
    raise SystemExit(f"expected 116 HPatches sequences, found {len(sequences)}")
print(
    {
        "gpu": torch.cuda.get_device_name(0),
        "cuda": torch.version.cuda,
        "torch": torch.__version__,
        "vram_gib": round(torch.cuda.get_device_properties(0).total_memory / 2**30, 2),
        "cpu_count": os.cpu_count(),
        "hpatches_sequences": len(sequences),
    }
)
PY

mkdir -p "$RUN_ROOT"/{baseline,seed0,seed1,seed2,analysis}
python -m pytest -q tests/test_evaluation.py tests/test_corruptions.py
nvidia-smi -q > "$RUN_ROOT/gpu_inventory.txt"
python -m pip freeze > "$RUN_ROOT/pip_freeze.txt"
date -u +"%Y-%m-%dT%H:%M:%SZ" > "$RUN_ROOT/started_utc.txt"

nvidia-smi \
  --query-gpu=timestamp,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw,temperature.gpu \
  --format=csv -l 10 > "$RUN_ROOT/telemetry.csv" &
MONITOR_PID=$!
trap 'kill "$MONITOR_PID" 2>/dev/null || true' EXIT

names=(baseline seed0 seed1 seed2)
checkpoints=(
  ""
  "outputs/vast_scale_calibration_20260727/checkpoints/alpha_025_seed0.pt"
  "outputs/vast_scale_calibration_20260727/checkpoints/alpha_025_seed1.pt"
  "outputs/vast_scale_calibration_20260727/checkpoints/alpha_025_seed2.pt"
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
      command+=(--checkpoint "$checkpoint")
    fi
    "${command[@]}" &
    pids+=("$!")
  done
done

failed=0
for pid in "${pids[@]}"; do
  if ! wait "$pid"; then
    failed=1
  fi
done
if [[ "$failed" -ne 0 ]]; then
  echo "At least one evaluation shard failed" >&2
  exit 3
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

date -u +"%Y-%m-%dT%H:%M:%SZ" > "$RUN_ROOT/completed_utc.txt"
kill "$MONITOR_PID" 2>/dev/null || true
trap - EXIT

find "$RUN_ROOT" -type f ! -name SHA256SUMS -print0 \
  | sort -z \
  | xargs -0 sha256sum > "$RUN_ROOT/SHA256SUMS"
tar -czf "${RUN_ROOT}.tar.gz" "$RUN_ROOT"
sha256sum "${RUN_ROOT}.tar.gz" > "${RUN_ROOT}.tar.gz.sha256"
echo "PASS: full calibrated profile completed and archived at ${RUN_ROOT}.tar.gz"
