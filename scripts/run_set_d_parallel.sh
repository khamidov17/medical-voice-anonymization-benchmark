#!/bin/bash
# Phase 6 — Set D noise-overlay parallel launcher. Mac/local only.
set -uo pipefail

REPO="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO"

NUM_SHARDS="${1:-6}"
SET_C_ROOT="${SET_C_ROOT:-$REPO/data/processed/set_c}"
NOISE_POOL="${NOISE_POOL:-$REPO/data/noise_pool/manifest.json}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$REPO/data/processed/set_d}"

LOG_DIR="$OUTPUT_ROOT/_logs"
mkdir -p "$LOG_DIR"

PY="$REPO/.venv/bin/python"

echo "=== Set D build launcher (phase6-rev2, $NUM_SHARDS parallel workers) ==="
echo "  start: $(date '+%Y-%m-%d %H:%M:%S')"

PIDS=()
for ((SHARD=0; SHARD<NUM_SHARDS; SHARD++)); do
  LOG="$LOG_DIR/build_shard_$(printf '%02d' "$SHARD").log"
  (
    "$PY" "$REPO/scripts/build_set_d.py" \
      --shard "$SHARD" --num-shards "$NUM_SHARDS" \
      --set-c-root "$SET_C_ROOT" \
      --noise-pool "$NOISE_POOL" \
      --output-root "$OUTPUT_ROOT" \
      > "$LOG" 2>&1
  ) &
  PIDS+=($!)
done

echo "spawned ${#PIDS[@]} workers (PIDs: ${PIDS[*]})"
FAILED=0
for PID in "${PIDS[@]}"; do
  if ! wait "$PID"; then FAILED=$((FAILED + 1)); fi
done

echo "=== Set D build complete: $FAILED workers failed / ${#PIDS[@]} ==="
echo "  end: $(date '+%Y-%m-%d %H:%M:%S')"
exit $FAILED
