#!/bin/bash
# Phase 3 — Set A multi-GPU launcher.
#
# Spawns one synth_set_a.py worker per GPU (0..5), each pinned to its own
# device via CUDA_VISIBLE_DEVICES, processing a disjoint hash-sharded
# subset of the 1628 dialogs.
#
# GPUs 6 and 7 are skipped (known error state on this host — see
# user's prior project notes).
#
# Logs land in data/processed/set_a/_logs/gpu_N.log so you can tail any
# worker independently. Exits non-zero if any worker fails.
#
# Usage:
#   bash scripts/run_set_a_parallel.sh                 # all GPUs 0-5
#   bash scripts/run_set_a_parallel.sh 0 1 2           # only GPUs 0,1,2
#   NUM_SHARDS=4 bash scripts/run_set_a_parallel.sh    # 4 shards instead of 6

set -uo pipefail

REPO="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO"

# GPUs to use: arg list, or default 0..5 (skip 6,7 which are flaky).
if [ "$#" -ge 1 ]; then
  GPUS=("$@")
else
  GPUS=(0 1 2 3 4 5)
fi

NUM_SHARDS="${NUM_SHARDS:-${#GPUS[@]}}"
LOG_DIR="$REPO/data/processed/set_a/_logs"
mkdir -p "$LOG_DIR"

PY="$REPO/.venv/bin/python"
if [ ! -x "$PY" ]; then
  echo "ERROR: venv python not found at $PY" >&2
  exit 2
fi

echo "=== Phase 3 — Set A multi-GPU launcher ==="
echo "  workers: ${#GPUS[@]} (GPUs: ${GPUS[*]})"
echo "  num_shards: $NUM_SHARDS"
echo "  log dir: $LOG_DIR"
echo "  start: $(date '+%Y-%m-%d %H:%M:%S')"
echo

PIDS=()
SHARD_INDEX=0
for GPU in "${GPUS[@]}"; do
  LOG="$LOG_DIR/gpu_${GPU}.log"
  echo "  spawn GPU=$GPU shard=$SHARD_INDEX/$NUM_SHARDS -> $LOG"
  (
    CUDA_VISIBLE_DEVICES="$GPU" \
    "$PY" "$REPO/scripts/synth_set_a.py" \
      --shard "$SHARD_INDEX" \
      --num-shards "$NUM_SHARDS" \
      > "$LOG" 2>&1
  ) &
  PIDS+=($!)
  SHARD_INDEX=$((SHARD_INDEX + 1))
done

echo
echo "All ${#PIDS[@]} workers spawned. Waiting..."
echo "Tail a worker: tail -f $LOG_DIR/gpu_<N>.log"
echo

# Wait for all, collecting exit codes.
FAILED=0
for PID in "${PIDS[@]}"; do
  if ! wait "$PID"; then
    FAILED=$((FAILED + 1))
  fi
done

echo
echo "=== Phase 3 complete ==="
echo "  end: $(date '+%Y-%m-%d %H:%M:%S')"
echo "  workers failed: $FAILED / ${#PIDS[@]}"

# Aggregate quick stats from per-dialog manifests.
N=$(find data/processed/set_a -mindepth 2 -name manifest.json | wc -l)
echo "  manifests written: $N (target: 1628)"

exit $FAILED
