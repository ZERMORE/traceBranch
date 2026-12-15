#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
phase=${1:-check}
case "$phase" in
  check|smoke|full|analyze) ;;
  *) echo "Usage: bash scripts/run.sh check|smoke|full|analyze" >&2; exit 2 ;;
esac
root=${DATA_ROOT:-/home/wxh/wdl/data}
src=${SOURCE_DIR:-$root/results/OODmethod/full-math-fisher-v1/qwen3-math}
out=${RESULT_ROOT:-$root/results/traceBranch}/${RUN_ID:-fos01_qwen3_math_v1}
export CUDA_VISIBLE_DEVICES="${GPU:-${CUDA_VISIBLE_DEVICES:-0}}"
export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
mkdir -p "$out"
exec 9>"$out/run.lock"
flock -n 9 || { echo "Already running: $out" >&2; exit 1; }
echo "[$(date -Is)] phase=$phase gpu=$CUDA_VISIBLE_DEVICES source=$src output=$out"
opt=()
if [[ -n "${MODEL_PATH:-}" ]]; then opt+=(--model "$MODEL_PATH"); fi
exec python -u experiment.py "$phase" --source "$src" --output "$out" \
  --seed "${SEED:-42}" --batch "${BATCH:-12}" --budget "${BUDGET:-2048}" "${opt[@]}"
