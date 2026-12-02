#!/bin/bash
# Phase 5 — emotion labelling parallel launcher.
# Spawns N workers that each call `claude -p --model sonnet` per dialog.
# Default 4 parallel processes
# shares the user's subscription, so we stay conservative on concurrency.
# Logs in data/processed/emotion_labels/_logs/label_shard_NN.log.
set -uo pipefail

REPO="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO"

NUM_SHARDS="${1:-4}"

LOG_DIR="$REPO/data/processed/emotion_labels/_logs"
mkdir -p "$LOG_DIR"

PY="$REPO/.venv/bin/python"

echo "=== Emotion labelling launcher ($NUM_SHARDS parallel workers) ==="
echo "  start: $(date '+%Y-%m-%d %H:%M:%S')"

PIDS=()
for ((SHARD=0; SHARD<NUM_SHARDS; SHARD++)); do
  LOG="$LOG_DIR/label_shard_$(printf '%02d' "$SHARD").log"
  (
    "$PY" "$REPO/scripts/label_emotions.py" \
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

echo "=== Labelling complete: $FAILED workers failed / ${#PIDS[@]} ==="
echo "  end: $(date '+%Y-%m-%d %H:%M:%S')"
exit $FAILED
