#!/bin/bash
# Phase 4 — Set B overlap-mix parallel launcher.
# Phase 4 is CPU-only — no GPU needed. The shard count just sets the worker
# parallelism. Defaults to 6 (matching the Phase 3 launcher pattern).
# Logs land in data/processed/set_b/_logs/build_shard_NN.log
set -uo pipefail

REPO="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO"

NUM_SHARDS="${1:-6}"

LOG_DIR="$REPO/data/processed/set_b/_logs"
mkdir -p "$LOG_DIR"

PY="$REPO/.venv/bin/python"

echo "=== Set B build launcher (rev 8, $NUM_SHARDS parallel workers) ==="
echo "  start: $(date '+%Y-%m-%d %H:%M:%S')"

PIDS=()
for ((SHARD=0; SHARD<NUM_SHARDS; SHARD++)); do
  LOG="$LOG_DIR/build_shard_$(printf '%02d' "$SHARD").log"
  (
    "$PY" "$REPO/scripts/build_set_b.py" \
      --shard "$SHARD" --num-shards "$NUM_SHARDS" \
      > "$LOG" 2>&1
  ) &
  PIDS+=($!)
done

echo "spawned ${#PIDS[@]} workers (PIDs: ${PIDS[*]})"
FAILED=0
for PID in "${PIDS[@]}"; do
  if ! wait "$PID"; then FAILED=$((FAILED + 1)); fi
done

echo "=== Set B build complete: $FAILED workers failed / ${#PIDS[@]} ==="
echo "  end: $(date '+%Y-%m-%d %H:%M:%S')"
exit $FAILED
