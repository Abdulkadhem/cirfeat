#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-/workspace/cirfeat}"
RUN_ROOT="${RUN_ROOT:-outputs/vast_improvements}"
BATCH_SIZE="${BATCH_SIZE:-32}"
WORKERS="${WORKERS:-6}"
RUN_FULL="${RUN_FULL:-1}"
PREFLIGHT_ONLY="${PREFLIGHT_ONLY:-0}"
MAX_STEPS="${MAX_STEPS:-}"
export RUN_ROOT

cd "$PROJECT_ROOT"
if [[ -f /venv/main/bin/activate ]]; then
  source /venv/main/bin/activate
fi
mkdir -p "$RUN_ROOT"

experiments=(dynamic balanced local multiscale)

config_for() {
  case "$1" in
    dynamic) echo "configs/train_frequency_gated_dynamic.yaml" ;;
    balanced) echo "configs/train_frequency_gated_balanced.yaml" ;;
    local) echo "configs/train_frequency_gated_local.yaml" ;;
    multiscale) echo "configs/train_frequency_gated_multiscale.yaml" ;;
    *) echo "Unknown experiment: $1" >&2; return 2 ;;
  esac
}

method_for() {
  case "$1" in
    multiscale) echo "cirfeat_frequency_gated_multiscale" ;;
    dynamic|balanced|local) echo "cirfeat_frequency_gated" ;;
    *) echo "Unknown experiment: $1" >&2; return 2 ;;
  esac
}

train_experiment() {
  local experiment="$1"
  local seed="${2:-0}"
  local command=(
    python scripts/train_adapter.py
    --config "$(config_for "$experiment")" \
    --device cuda \
    --data-root data/coco/val2017 \
    --output-directory "$RUN_ROOT/training/${experiment}_seed${seed}" \
    --batch-size "$BATCH_SIZE" \
    --workers "$WORKERS" \
    --seed "$seed"
  )
  if [[ -n "$MAX_STEPS" ]]; then
    command+=(--max-steps "$MAX_STEPS")
  fi
  "${command[@]}"
}

seed0_pids=()
for experiment in "${experiments[@]}"; do
  train_experiment "$experiment" 0 &
  seed0_pids+=("$!")
done
for pid in "${seed0_pids[@]}"; do
  wait "$pid"
done

if [[ "$PREFLIGHT_ONLY" == "1" ]]; then
  echo "Improvement preflight completed."
  exit 0
fi

python scripts/run_evaluation.py \
  --methods xfeat --profile gate --device cuda --top-k 1024 \
  --inference-batch-size 16 \
  --output-root "$RUN_ROOT/evaluation/baseline"

analysis_args=(
  --baseline xfeat
  --method "xfeat=$RUN_ROOT/evaluation/baseline/xfeat_gate.csv"
)
for experiment in "${experiments[@]}"; do
  method="$(method_for "$experiment")"
  python scripts/run_evaluation.py \
    --methods xfeat --profile gate --device cuda --top-k 1024 \
    --inference-batch-size 16 \
    --checkpoint "$RUN_ROOT/training/${experiment}_seed0/best.pt" \
    --output-root "$RUN_ROOT/evaluation/${experiment}_seed0"
  analysis_args+=(
    --method "$experiment=$RUN_ROOT/evaluation/${experiment}_seed0/${method}_gate.csv"
  )
done

python scripts/analyze_results.py \
  "${analysis_args[@]}" \
  --output-root "$RUN_ROOT/gate_analysis"

selected="$(tr -d '\r\n' < "$RUN_ROOT/gate_analysis/selected_candidate.txt")"
echo "Gate-selected improvement: $selected"

selected_pids=()
for seed in 1 2; do
  train_experiment "$selected" "$seed" &
  selected_pids+=("$!")
done
for pid in "${selected_pids[@]}"; do
  wait "$pid"
done

selected_method="$(method_for "$selected")"
for seed in 1 2; do
  python scripts/run_evaluation.py \
    --methods xfeat --profile gate --device cuda --top-k 1024 \
    --inference-batch-size 16 \
    --checkpoint "$RUN_ROOT/training/${selected}_seed${seed}/best.pt" \
    --output-root "$RUN_ROOT/evaluation/${selected}_seed${seed}"
done

if [[ "$RUN_FULL" == "1" ]]; then
  python scripts/run_evaluation.py \
    --methods xfeat --profile full --device cuda --top-k 1024 \
    --inference-batch-size 32 \
    --output-root "$RUN_ROOT/full/baseline"
  python scripts/run_evaluation.py \
    --methods xfeat --profile full --device cuda --top-k 1024 \
    --inference-batch-size 32 \
    --checkpoint "$RUN_ROOT/training/${selected}_seed0/best.pt" \
    --output-root "$RUN_ROOT/full/${selected}_seed0"
  python scripts/analyze_results.py \
    --baseline xfeat \
    --method "xfeat=$RUN_ROOT/full/baseline/xfeat_full.csv" \
    --method "$selected=$RUN_ROOT/full/${selected}_seed0/${selected_method}_full.csv" \
    --output-root "$RUN_ROOT/full_analysis"
fi

python - <<'PY'
from pathlib import Path
import hashlib
import os

root = Path(os.environ["RUN_ROOT"])
lines = []
for path in sorted(root.rglob("*")):
    if path.is_file() and path.name != "SHA256SUMS":
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        lines.append(f"{digest}  {path.as_posix()}")
(root / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")
PY

tar -czf "${RUN_ROOT}.tar.gz" "$RUN_ROOT"
echo "Completed improvement round. Results archive: ${RUN_ROOT}.tar.gz"
