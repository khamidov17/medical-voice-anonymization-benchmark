#!/bin/bash
# Phase 5c — Set C overlap-mix parallel launcher.
# Re-uses Phase 4's build_set_b.py driver with --input-root / --output-root
# pointing at Set C. CPU-only — `--shard` is just for worker parallelism.
# Logs in data/processed/set_c/_logs/build_shard_NN.log
set -uo pipefail

REPO="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO"

NUM_SHARDS="${1:-6}"

INPUT_ROOT="$REPO/data/processed/set_c_perturn"
OUTPUT_ROOT="$REPO/data/processed/set_c"
LOG_DIR="$OUTPUT_ROOT/_logs"
mkdir -p "$LOG_DIR"

if [ ! -d "$INPUT_ROOT" ]; then
  echo "ERROR: Set C per-turn root does not exist: $INPUT_ROOT" >&2
  echo "       Phase 5b must finish before Phase 5c can run." >&2
  exit 2
fi

PY="$REPO/.venv/bin/python"

echo "=== Set C overlap build ($NUM_SHARDS workers) ==="
echo "  start:  $(date '+%Y-%m-%d %H:%M:%S')"
echo "  input:  $INPUT_ROOT"
echo "  output: $OUTPUT_ROOT"

PIDS=()
for ((SHARD=0; SHARD<NUM_SHARDS; SHARD++)); do
  LOG="$LOG_DIR/build_shard_$(printf '%02d' "$SHARD").log"
  (
    "$PY" "$REPO/scripts/build_set_b.py" \
      --shard "$SHARD" --num-shards "$NUM_SHARDS" \
      --input-root "$INPUT_ROOT" \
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

echo "=== Set C overlap complete: $FAILED workers failed / ${#PIDS[@]} ==="
echo "  end: $(date '+%Y-%m-%d %H:%M:%S')"
exit $FAILED
