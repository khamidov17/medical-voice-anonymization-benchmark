#!/bin/bash
# Phase 5b — Set C multi-GPU launcher.

set -uo pipefail

REPO="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO"

if [ "$#" -ge 1 ]; then
  GPUS=("$@")
else
  GPUS=(0 1 2 3 4 5)
fi

# NUM_SHARDS defaults to the number of GPU args — sharding across fewer
# workers than shards would silently leave dialogs unrendered.
NUM_SHARDS="${NUM_SHARDS:-${#GPUS[@]}}"
if [ "${#GPUS[@]}" -ne "$NUM_SHARDS" ]; then
  echo "ERROR: GPU count (${#GPUS[@]}) must match NUM_SHARDS ($NUM_SHARDS)." >&2
  echo "       Pass NUM_SHARDS=N as an env var only if you intend to" >&2
  echo "       split across that many shards and you understand the consequences." >&2
  exit 2
fi
LOG_DIR="$REPO/data/processed/set_c_perturn/_logs"
mkdir -p "$LOG_DIR"

PY="$REPO/.venv/bin/python"
if [ ! -x "$PY" ]; then
  echo "ERROR: venv python not found at $PY" >&2
  exit 2
fi

echo "=== Phase 5b — Set C multi-GPU launcher ==="
echo "  workers: ${#GPUS[@]} (GPUs: ${GPUS[*]})"
echo "  num_shards: $NUM_SHARDS"
echo "  log dir: $LOG_DIR"
echo "  start: $(date '+%Y-%m-%d %H:%M:%S')"
echo

PIDS=()
SHARD_INDEX=0
for GPU in "${GPUS[@]}"; do
  LOG="$LOG_DIR/synth_shard_$(printf '%02d' "$SHARD_INDEX").log"
  echo "  spawn GPU=$GPU shard=$SHARD_INDEX/$NUM_SHARDS -> $LOG"
  (
    CUDA_VISIBLE_DEVICES="$GPU" \
    "$PY" "$REPO/scripts/synth_set_c.py" \
      --shard "$SHARD_INDEX" \
      --num-shards "$NUM_SHARDS" \
      > "$LOG" 2>&1
  ) &
  PIDS+=($!)
  SHARD_INDEX=$((SHARD_INDEX + 1))
done

echo
echo "All ${#PIDS[@]} workers spawned. Waiting..."
echo "Tail a worker: tail -f $LOG_DIR/synth_shard_NN.log"
echo

FAILED=0
for PID in "${PIDS[@]}"; do
  if ! wait "$PID"; then
    FAILED=$((FAILED + 1))
  fi
done

echo
echo "=== Phase 5b Set C complete ==="
echo "  end: $(date '+%Y-%m-%d %H:%M:%S')"
echo "  workers failed: $FAILED / ${#PIDS[@]}"

N=$(find data/processed/set_c_perturn -mindepth 2 -name manifest.json | wc -l)
echo "  manifests written: $N (target: 1628)"

exit $FAILED
