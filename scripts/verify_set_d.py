#!/usr/bin/env python
"""Post-run verifier for Phase 6 Set D."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from medical_bench.noise.overlay import CODE_REVISION, SNR_LEVELS_DB  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify completed Set D corpus.")
    parser.add_argument("--set-c-root", type=Path, default=REPO / "data" / "processed" / "set_c")
    parser.add_argument("--set-d-root", type=Path, default=REPO / "data" / "processed" / "set_d")
    parser.add_argument("--noise-pool", type=Path, default=REPO / "data" / "noise_pool" / "manifest.json")
    parser.add_argument("--snrs", nargs="*", type=float, default=list(SNR_LEVELS_DB))
    parser.add_argument("--snr-tolerance-db", type=float, default=0.01)
    args = parser.parse_args()

    expected_pool_version = json.loads(args.noise_pool.read_text())["version"]

    errors: list[str] = []
    expected = 0
    checked = 0
    for overlap_dir in sorted(args.set_c_root.glob("overlap_*")):
        if not overlap_dir.is_dir():
            continue
        overlap = overlap_dir.name
        for timing_path in sorted(overlap_dir.glob("*/timing.json")):
            dialog_dir = timing_path.parent.name
            for snr in args.snrs:
                expected += 1
                out_dir = args.set_d_root / f"snr_{int(snr):02d}" / overlap / dialog_dir
                wav = out_dir / "dialog.wav"
                timing = out_dir / "timing.json"
                if not wav.is_file() or not timing.is_file():
                    errors.append(f"missing output: {out_dir.relative_to(REPO)}")
                    continue
                try:
                    payload = json.loads(timing.read_text())
                except json.JSONDecodeError:
                    errors.append(f"invalid timing json: {timing.relative_to(REPO)}")
                    continue
                checked += 1
                if payload.get("code_revision") != CODE_REVISION:
                    errors.append(f"bad code_revision: {timing.relative_to(REPO)}")
                if payload.get("noise_pool_version") != expected_pool_version:
                    errors.append(f"bad noise_pool_version: {timing.relative_to(REPO)}")
                actual = float(payload.get("noise_component_snr_db", 1e9))
                if abs(actual - float(snr)) > args.snr_tolerance_db:
                    errors.append(f"SNR drift {actual:.4f} for {timing.relative_to(REPO)}")

    print("=== Phase 6 Set D verify ===")
    print(f"outputs expected: {expected}")
    print(f"outputs checked: {checked}")
    if errors:
        print(f"errors: {len(errors)}")
        for err in errors[:100]:
            print(f"  - {err}")
        return 1
    print("status: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
