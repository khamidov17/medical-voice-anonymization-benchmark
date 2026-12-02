#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${ROOT}/.venv/bin/python"
if [[ ! -x "${PY}" ]]; then
  PY="python"
fi

INPUTS_ROOT="${1:-${ROOT}/data/processed/set_c}"
EVAL_DIR="${ROOT}/data/processed/eval"
mkdir -p "${EVAL_DIR}"

"${PY}" "${ROOT}/scripts/fit_uar_calibration.py" \
  --inputs-root "${ROOT}/data/processed/set_c_perturn" \
  --output "${EVAL_DIR}/uar_calibration.json"

pids=()
"${PY}" "${ROOT}/scripts/compute_eer.py" --inputs-root "${INPUTS_ROOT}" --output "${EVAL_DIR}/eer_rows.csv" &
pids+=("$!")
"${PY}" "${ROOT}/scripts/compute_wer.py" --inputs-root "${INPUTS_ROOT}" --output "${EVAL_DIR}/wer_rows.csv" &
pids+=("$!")
"${PY}" "${ROOT}/scripts/compute_summary.py" --inputs-root "${INPUTS_ROOT}" --output "${EVAL_DIR}/summary_rows.csv" &
pids+=("$!")
"${PY}" "${ROOT}/scripts/compute_uar.py" --inputs-root "${ROOT}/data/processed/set_c_perturn" --output "${EVAL_DIR}/uar_rows.csv" &
pids+=("$!")

status=0
for pid in "${pids[@]}"; do
  if ! wait "${pid}"; then
    status=1
  fi
done
exit "${status}"

