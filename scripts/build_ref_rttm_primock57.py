#!/usr/bin/env python
"""Build canonical reference RTTMs for the REAL PriMock57 dialogs (DER, Phase 8).

UNLIKE the synthetic sets (set_a/b/c/d), the REAL primock57 recordings are not
assembled by our mixer, so there is NO manifest-gap reconstruction and NO synthetic
CosyVoice padding to RMS-trim. The ground-truth who-spoke-when timeline is the
upstream reference:

    $REALMED/eval_ref/primock57_upstream.jsonl
    one JSON line per dialog: {dialog_id, turns:[{speaker_role, start_s, end_s, ...}]}

Spot-checked (day1_consultation01): upstream max(end_s)=456.891 s vs REAL
dialog.wav duration 457.92 s -> the upstream timeline corresponds to the REAL
recording (NOT the synthetic re-render). We therefore stamp each turn verbatim
from start_s/end_s.

Speaker label mapping (RTTM column 8): we use speaker_role directly ('doctor' /
'patient'). DER is permutation-invariant over labels (dscore solves the optimal
ref<->hyp speaker assignment), so the only requirement is that the two roles map
to two distinct, stable labels — which 'doctor'/'patient' satisfy.

Output: <out_root>/primock57/<safe_id>.rttm   (safe_id == dialog_id; primock57 ids
have no '::', so safe==raw). file-id (RTTM column 2) == safe_id so it pairs with the
DiariZen hypothesis RTTM (run_diarization writes sess_name=<dir name>=<safe_id>).

Overlap is preserved: upstream turns DO overlap (e.g. day1_consultation01 turn idx1
patient 3.907-4.907 s sits inside doctor turn idx0 2.533-12.500 s). We emit every
turn as its own SPEAKER row; dscore scores overlap (no --ignore_overlaps) so this is
protocol-faithful.

Usage:
    python scripts/build_ref_rttm_primock57.py \
        --upstream $REALMED/eval_ref/primock57_upstream.jsonl \
        --out-root $REALMED/eval_primock57/der/ref_rttm
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from medical_bench.overlap.rttm import RTTMRow, write_rttm  # noqa: E402

# Stamp seconds -> samples at this rate, then RTTMRow re-emits 3-decimal seconds.
# 16 kHz keeps sub-ms timing intact for any plausible primock57 SR (timings are in s).
_STAMP_SR = 16000


def _rows_for_dialog(file_id: str, turns: list[dict]) -> list[RTTMRow]:
    rows: list[RTTMRow] = []
    for t in turns:
        start = float(t["start_s"])
        end = float(t["end_s"])
        if end <= start:
            continue  # degenerate/zero-length turn -> not a speaker region
        role = str(t.get("speaker_role") or t.get("speaker_id"))
        rows.append(
            RTTMRow(
                dialog_id=file_id,
                speaker_id=role,
                start_sample=int(round(start * _STAMP_SR)),
                end_sample=int(round(end * _STAMP_SR)),
                sample_rate=_STAMP_SR,
            )
        )
    rows.sort(key=lambda r: r.start_sample)  # human-readable; dscore is order-agnostic
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description="Reference RTTMs for REAL primock57 (DER).")
    ap.add_argument("--upstream", type=Path, required=True,
                    help="primock57_upstream.jsonl (one dialog per line).")
    ap.add_argument("--out-root", type=Path, required=True,
                    help="ref RTTMs go to <out-root>/primock57/<dialog_id>.rttm")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    out_dir = args.out_root / "primock57"
    out_dir.mkdir(parents=True, exist_ok=True)

    n_ok = n_skip = n_empty = 0
    seen: set[str] = set()
    for ln in args.upstream.read_text().splitlines():
        ln = ln.strip()
        if not ln:
            continue
        d = json.loads(ln)
        file_id = str(d["dialog_id"])  # primock57 ids have no '::' -> safe == raw
        if file_id in seen:
            print(f"[DUP] duplicate dialog_id {file_id}, skipping", file=sys.stderr)
            continue
        seen.add(file_id)
        out = out_dir / f"{file_id}.rttm"
        if out.is_file() and not args.force:
            n_skip += 1
            continue
        rows = _rows_for_dialog(file_id, d["turns"])
        if not rows:
            n_empty += 1
            print(f"[EMPTY] {file_id}: no usable turns", file=sys.stderr)
            continue
        write_rttm(out, rows)
        n_ok += 1

    print(f"primock57 ref: {n_ok} written, {n_skip} skipped, {n_empty} empty "
          f"({len(seen)} dialogs seen)")
    return 0 if n_empty == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
