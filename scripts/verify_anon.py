#!/usr/bin/env python
"""Post-hoc QA for Phase 7 anonymized outputs."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import soundfile as sf

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from medical_bench.anon.pipeline import CODE_REVISION  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify Phase 7 anonymized output tree.")
    parser.add_argument("--root", type=Path, default=REPO / "data" / "processed" / "anon")
    parser.add_argument("--variant", choices=["predicted", "oracle"], required=True)
    args = parser.parse_args()

    root = args.root / args.variant
    if not root.is_dir():
        print(f"missing output root: {root}", file=sys.stderr)
        return 2

    n_ok = n_failed = n_bad = 0
    for timing_path in sorted(root.glob("**/timing.json")):
        wav_path = timing_path.parent / "dialog.wav"
        try:
            payload = json.loads(timing_path.read_text())
            if payload.get("code_revision") != CODE_REVISION:
                raise ValueError(f"bad code_revision: {payload.get('code_revision')}")
            if payload.get("anon_variant") != args.variant:
                raise ValueError(f"bad variant: {payload.get('anon_variant')}")
            if not wav_path.is_file():
                raise FileNotFoundError(wav_path)
            info = sf.info(str(wav_path))
            if info.samplerate != 24_000 or info.frames <= 0:
                raise ValueError(f"bad wav shape: sr={info.samplerate}, frames={info.frames}")
            n_ok += 1
        except Exception as e:
            n_bad += 1
            print(f"BAD {timing_path}: {e}", file=sys.stderr)

    for _sentinel in root.glob("**/*.failed.json"):
        n_failed += 1

    print(f"variant={args.variant} ok={n_ok} failed_sentinels={n_failed} bad={n_bad}")
    return 0 if n_bad == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
