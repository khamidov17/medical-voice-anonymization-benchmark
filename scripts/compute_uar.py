#!/usr/bin/env python
"""Compute Phase 8 UAR rows for an input tree."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from medical_bench.eval import CANONICAL_COLUMNS  # noqa: E402
from collections import defaultdict  # noqa: E402

from medical_bench.eval.uar import AVDModel, build_bucket_uar_row  # noqa: E402
from medical_bench.eval.uar_calibration import AVDLogisticCalibrator  # noqa: E402
from eval_common import (  # noqa: E402
    infer_anon_method,
    infer_overlap,
    infer_snr,
    infer_source_set,
    infer_variant,
    load_upstream,
)


def infer_bucket(path: Path, root: Path, manifest: dict, upstream: dict | None) -> dict[str, str]:
    rel = path.parent.relative_to(root).parts
    return {
        "split": str(manifest.get("split") or (upstream or {}).get("split", "")),
        "source_set": infer_source_set(root, rel),
        "overlap": infer_overlap(rel),
        "snr": infer_snr(rel),
        "variant": infer_variant(root, rel),
        "anon_method": infer_anon_method(root),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs-root", type=Path, required=True)
    parser.add_argument("--processed-root", type=Path, default=REPO / "data" / "processed")
    parser.add_argument("--calibration", type=Path, default=REPO / "data" / "processed" / "eval" / "uar_calibration.json")
    parser.add_argument("--output", type=Path, default=REPO / "data" / "processed" / "eval" / "uar_rows.csv")
    args = parser.parse_args()

    calibrator = AVDLogisticCalibrator.load(args.calibration)
    model = AVDModel()
    upstream = load_upstream(args.processed_root)

    # group manifests by bucket FIRST,
    # then aggregate per-class recall across ALL eligible turns in each
    # bucket. The previous code computed per-dialog UAR and let
    # compile_results mean it, which biased per-dialog and dropped absent
    # classes per dialog.
    by_bucket: dict[tuple, list[list[dict]]] = defaultdict(list)
    bucket_meta: dict[tuple, dict[str, str]] = {}
    for manifest_path in sorted(args.inputs_root.glob("**/manifest.json")):
        manifest = json.loads(manifest_path.read_text())
        dialog = upstream.get(str(manifest.get("dialog_id")), {})
        bucket = infer_bucket(manifest_path, args.inputs_root, manifest, dialog)
        key = (bucket["split"], bucket["source_set"], bucket["overlap"],
               bucket["snr"], bucket["variant"], bucket["anon_method"])
        by_bucket[key].append(list(manifest.get("turns", [])))
        bucket_meta[key] = bucket

    rows = []
    for key, dialog_turns_list in sorted(by_bucket.items()):
        bucket = bucket_meta[key]
        rows.append(
            build_bucket_uar_row(
                dialog_turns=dialog_turns_list,
                avd_model=model,
                calibrator=calibrator,
                repo_root=REPO,
                **bucket,
            )
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CANONICAL_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {len(rows)} per-bucket rows to {args.output} "
          f"(from {sum(len(v) for v in by_bucket.values())} dialogs)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
