#!/usr/bin/env python
"""Compute Phase 8 summary rows for a deterministic dialog subsample."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from medical_bench.eval import CANONICAL_COLUMNS  # noqa: E402
from medical_bench.eval.summary import build_summary_rows, subsample_dialogs  # noqa: E402
from medical_bench.eval.wer import ParakeetASR  # noqa: E402
from compute_wer import infer_bucket  # noqa: E402
from eval_common import load_upstream  # noqa: E402


def reference_summary(dialog: dict) -> str:
    return str(dialog.get("section_text") or dialog.get("note") or "")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs-root", type=Path, required=True)
    parser.add_argument("--processed-root", type=Path, default=REPO / "data" / "processed")
    parser.add_argument("--max-per-bucket", type=int, default=200)
    parser.add_argument("--output", type=Path, default=REPO / "data" / "processed" / "eval" / "summary_rows.csv")
    args = parser.parse_args()

    upstream = load_upstream(args.processed_root)
    candidates: list[dict] = []
    for wav_path in sorted(args.inputs_root.glob("**/dialog.wav")):
        manifest_path = wav_path.parent / "manifest.json"
        timing_path = wav_path.parent / "timing.json"
        manifest = json.loads(manifest_path.read_text()) if manifest_path.is_file() else {}
        if not manifest and timing_path.is_file():
            manifest = json.loads(timing_path.read_text())
        dialog_id = str(manifest.get("dialog_id") or wav_path.parent.name.replace("__", "::"))
        dialog = upstream.get(dialog_id, {})
        candidates.append(
            {
                "dialog_id": dialog_id,
                "wav_path": wav_path,
                "reference_summary": reference_summary(dialog),
                **infer_bucket(wav_path, args.inputs_root, manifest, dialog),
            }
        )

    asr = ParakeetASR()
    rows = []
    for item in subsample_dialogs(candidates, max_per_bucket=args.max_per_bucket):
        rows.extend(
            build_summary_rows(
                dialog_id=item["dialog_id"],
                reference_summary=item["reference_summary"],
                wav_path=item["wav_path"],
                asr=asr,
                split=item["split"],
                source_set=item["source_set"],
                overlap=item["overlap"],
                snr=item["snr"],
                variant=item["variant"],
                anon_method=item["anon_method"],
            )
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CANONICAL_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {len(rows)} rows to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
