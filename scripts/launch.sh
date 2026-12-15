#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
phase=${1:-smoke}
case "$phase" in smoke|full|analyze) ;; *) echo "Usage: bash scripts/launch.sh smoke|full|analyze"; exit 2 ;; esac
logs=${LOG_DIR:-${DATA_ROOT:-/home/wxh/wdl/data}/logs/traceBranch}
mkdir -p "$logs"
log="$logs/${RUN_ID:-fos01_qwen3_math_v1}_${phase}.log"
test -r scripts/run.sh && test -r experiment.py || { echo "Incomplete project"; exit 1; }
nohup bash scripts/run.sh "$phase" </dev/null >>"$log" 2>&1 &
pid=$!
echo "pid=$pid log=$log"
sleep 1
if ! kill -0 "$pid" 2>/dev/null; then
  tail -n 30 "$log"
  wait "$pid"
fi
