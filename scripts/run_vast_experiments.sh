#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-/workspace/cirfeat}"
RUN_ROOT="${RUN_ROOT:-outputs/vast_seed0}"
BATCH_SIZE="${BATCH_SIZE:-32}"
WORKERS="${WORKERS:-8}"
MAX_STEPS="${MAX_STEPS:-}"
export RUN_ROOT

cd "$PROJECT_ROOT"
if [[ -f /venv/main/bin/activate ]]; then
  source /venv/main/bin/activate
fi
mkdir -p "$RUN_ROOT"

train_variant() {
  local variant="$1"
  local seed="${2:-0}"
  local config="configs/train_${variant}.yaml"
  local destination="$RUN_ROOT/training/${variant}_seed${seed}"
  local command=(
    python scripts/train_adapter.py
    --config "$config"
    --device cuda
    --data-root data/coco/val2017
    --output-directory "$destination"
    --batch-size "$BATCH_SIZE"
    --workers "$WORKERS"
    --seed "$seed"
  )
  if [[ -n "$MAX_STEPS" ]]; then
    command+=(--max-steps "$MAX_STEPS")
  fi
  "${command[@]}"
}

seed0_pids=()
for variant in spatial frequency frequency_gated; do
  train_variant "$variant" 0 &
  seed0_pids+=("$!")
done
for pid in "${seed0_pids[@]}"; do
  wait "$pid"
done

python scripts/run_evaluation.py \
  --methods xfeat --profile gate --device cuda --top-k 1024 \
  --inference-batch-size 16 \
  --output-root "$RUN_ROOT/evaluation/baseline"
for variant in spatial frequency frequency_gated; do
  python scripts/run_evaluation.py \
    --methods xfeat --profile gate --device cuda --top-k 1024 \
    --inference-batch-size 16 \
    --checkpoint "$RUN_ROOT/training/${variant}_seed0/best.pt" \
    --output-root "$RUN_ROOT/evaluation/$variant"
done

python scripts/analyze_results.py \
  --baseline xfeat \
  --method "xfeat=$RUN_ROOT/evaluation/baseline/xfeat_gate.csv" \
  --method "spatial=$RUN_ROOT/evaluation/spatial/cirfeat_spatial_gate.csv" \
  --method "frequency=$RUN_ROOT/evaluation/frequency/cirfeat_frequency_gate.csv" \
  --method "frequency_gated=$RUN_ROOT/evaluation/frequency_gated/cirfeat_frequency_gated_gate.csv" \
  --output-root "$RUN_ROOT/analysis"

selected_variant="$(tr -d '\r\n' < "$RUN_ROOT/analysis/selected_candidate.txt")"
echo "Gate-selected variant: $selected_variant"

selected_pids=()
for seed in 1 2; do
  train_variant "$selected_variant" "$seed" &
  selected_pids+=("$!")
done
for pid in "${selected_pids[@]}"; do
  wait "$pid"
done

for seed in 1 2; do
  python scripts/run_evaluation.py \
    --methods xfeat --profile gate --device cuda --top-k 1024 \
    --inference-batch-size 16 \
    --checkpoint "$RUN_ROOT/training/${selected_variant}_seed${seed}/best.pt" \
    --output-root "$RUN_ROOT/evaluation/${selected_variant}_seed${seed}"
done

python - <<'PY'
from pathlib import Path
import hashlib
import os

root = Path(os.environ["RUN_ROOT"])
lines = []
for path in sorted(root.rglob("*")):
    if path.is_file():
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        lines.append(f"{digest}  {path.as_posix()}")
(root / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")
PY

tar -czf "${RUN_ROOT}.tar.gz" "$RUN_ROOT"
echo "Completed. Results archive: ${RUN_ROOT}.tar.gz"
