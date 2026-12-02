#!/usr/bin/env python
"""Fit Phase 8 UAR calibration from Set C realized non-neutral turns."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from medical_bench.eval.uar import AVDModel  # noqa: E402
from medical_bench.eval.uar_calibration import (  # noqa: E402
    AVDLogisticCalibrator,
    sample_calibration_examples,
)


def iter_manifests(root: Path) -> list[dict]:
    manifests: list[dict] = []
    for path in sorted(root.glob("**/manifest.json")):
        manifests.append(json.loads(path.read_text()))
    return manifests


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs-root", type=Path, default=REPO / "data" / "processed" / "set_c_perturn")
    parser.add_argument("--output", type=Path, default=REPO / "data" / "processed" / "eval" / "uar_calibration.json")
    parser.add_argument("--per-class", type=int, default=40)
    parser.add_argument("--minimum-per-class", type=int, default=10)
    args = parser.parse_args()

    manifests = iter_manifests(args.inputs_root)
    examples = sample_calibration_examples(
        manifests,
        per_class=args.per_class,
        minimum_per_class=args.minimum_per_class,
        repo_root=REPO,
    )
    model = AVDModel()
    vectors = [model.predict_avd(ex.wav_path) for ex in examples]
    labels = [ex.requested_emotion for ex in examples]
    calibrator = AVDLogisticCalibrator.fit(vectors, labels)
    payload = calibrator.to_json_dict()
    payload["examples"] = [
        {
            "dialog_id": ex.dialog_id,
            "turn_index": ex.turn_index,
            "requested_emotion": ex.requested_emotion,
            "wav_path": str(ex.wav_path),
        }
        for ex in examples
    ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.output.with_suffix(".json.partial")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True))
    tmp.replace(args.output)
    print(f"wrote {args.output} with {len(examples)} examples")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

