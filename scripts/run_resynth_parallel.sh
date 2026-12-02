#!/bin/bash
# Phase 3 re-synth — 6-GPU parallel launcher for resynth_padded_turns.py.
# Only re-synthesizes turns that were padded in v1 (text < 24 chars).
# Logs land in data/processed/set_a/_logs/resynth_gpu_N.log
set -uo pipefail

REPO="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO"

GPUS=("${@:-0 1 2 3 4 5}")
if [ "$#" -eq 0 ]; then
  GPUS=(0 1 2 3 4 5)
fi

NUM_SHARDS=${#GPUS[@]}
LOG_DIR="$REPO/data/processed/set_a/_logs"
mkdir -p "$LOG_DIR"

PY="$REPO/.venv/bin/python"

echo "=== Re-synth launcher ==="
echo "  workers: ${#GPUS[@]} (GPUs ${GPUS[*]})"
echo "  start: $(date '+%H:%M:%S')"

PIDS=()
SHARD=0
for GPU in "${GPUS[@]}"; do
  LOG="$LOG_DIR/resynth_gpu_${GPU}.log"
  (
    CUDA_VISIBLE_DEVICES="$GPU" \
    "$PY" "$REPO/scripts/resynth_padded_turns.py" \
      --shard "$SHARD" --num-shards "$NUM_SHARDS" \
      > "$LOG" 2>&1
  ) &
  PIDS+=($!)
  SHARD=$((SHARD + 1))
done

echo "spawned ${#PIDS[@]} workers"
FAILED=0
for PID in "${PIDS[@]}"; do
  if ! wait "$PID"; then FAILED=$((FAILED + 1)); fi
done

echo "=== Re-synth complete: $FAILED workers failed / ${#PIDS[@]} ==="
echo "  end: $(date '+%H:%M:%S')"
exit $FAILED
