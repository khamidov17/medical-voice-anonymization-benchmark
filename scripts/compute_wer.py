#!/usr/bin/env python
"""Compute Phase 8 WER rows for an input tree."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from medical_bench.eval import CANONICAL_COLUMNS  # noqa: E402
from medical_bench.eval.wer import ParakeetASR, build_wer_rows, load_clinical_token_patterns  # noqa: E402
from eval_common import (  # noqa: E402
    infer_anon_method,
    infer_overlap,
    infer_snr,
    infer_source_set,
    infer_variant,
    load_upstream,
)


def reference_transcript(dialog: dict) -> str:
    return " ".join(str(t["text"]).strip() for t in dialog.get("turns", []))


def infer_bucket(path: Path, root: Path, manifest: dict, upstream: dict | None,
                 timing: dict | None = None) -> dict[str, str]:
    rel = path.parent.relative_to(root).parts
    return {
        "split": str(manifest.get("split") or (upstream or {}).get("split", "")),
        "source_set": infer_source_set(root, rel),
        "overlap": infer_overlap(rel),
        "snr": infer_snr(rel),
        "variant": infer_variant(root, rel, timing),
        "anon_method": infer_anon_method(root, rel, timing),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs-root", type=Path, required=True)
    parser.add_argument("--processed-root", type=Path, default=REPO / "data" / "processed")
    parser.add_argument("--clinical-tokens", type=Path, default=REPO / "data" / "processed" / "eval" / "clinical_tokens.txt")
    parser.add_argument("--output", type=Path, default=REPO / "data" / "processed" / "eval" / "wer_rows.csv")
    parser.add_argument("--shard-index", type=int, default=0,
                        help="0-based shard for parallel runs across GPUs")
    parser.add_argument("--num-shards", type=int, default=1,
                        help="total number of shards (md5(rel_path) mod num_shards)")
    args = parser.parse_args()
    # parser.error() not assert — asserts get stripped under `python -O`.
    if args.num_shards < 1:
        parser.error("--num-shards must be >= 1")
    if not (0 <= args.shard_index < args.num_shards):
        parser.error(
            f"--shard-index must be in [0, {args.num_shards}); got {args.shard_index}"
        )

    import hashlib

    def _keep_shard(rel: str) -> bool:
        h = int(hashlib.md5(rel.encode()).hexdigest()[:16], 16)
        return (h % args.num_shards) == args.shard_index

    upstream = load_upstream(args.processed_root)
    asr = ParakeetASR()
    patterns = load_clinical_token_patterns(args.clinical_tokens)
    rows = []
    n_processed = 0
    for wav_path in sorted(args.inputs_root.glob("**/dialog.wav")):
        rel = str(wav_path.relative_to(args.inputs_root))
        if not _keep_shard(rel):
            continue
        manifest_path = wav_path.parent / "manifest.json"
        timing_path = wav_path.parent / "timing.json"
        manifest = json.loads(manifest_path.read_text()) if manifest_path.is_file() else {}
        # Always load timing.json (independent of manifest). It carries the
        # authoritative anon_variant/anon_engine tags for anonymized outputs;
        # manifest.json is for the upstream source meta and may not exist.
        timing = json.loads(timing_path.read_text()) if timing_path.is_file() else {}
        if not manifest:
            manifest = timing  # keep prior behavior: fall back for split/dialog_id
        dialog_id = str(manifest.get("dialog_id") or wav_path.parent.name.replace("__", "::"))
        dialog = upstream.get(dialog_id, {})
        rows.extend(
            build_wer_rows(
                dialog_id=dialog_id,
                reference_transcript=reference_transcript(dialog),
                wav_path=wav_path,
                asr=asr,
                clinical_token_patterns=patterns,
                **infer_bucket(wav_path, args.inputs_root, manifest, dialog, timing),
            )
        )
        n_processed += 1
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CANONICAL_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    print(
        f"wrote {len(rows)} rows to {args.output}; "
        f"processed {n_processed} dialogs; "
        f"shard {args.shard_index}/{args.num_shards}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
