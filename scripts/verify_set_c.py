"""Post-run completeness verifier for Phase 5b Set C."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))

from synth_set_c import dialog_dir_name, load_all_upstream  # noqa: E402
from verify_smoke_set_c import SET_C, verify_manifest  # noqa: E402

PROCESSED = REPO / "data" / "processed"


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify completed Set C corpus.")
    parser.add_argument("--max-fallback-rate", type=float, default=0.01)
    args = parser.parse_args()

    upstream = load_all_upstream(PROCESSED)
    errors: list[str] = []
    n_non_neutral = 0
    n_fallback = 0

    for dialog_id in sorted(upstream):
        manifest_path = SET_C / dialog_dir_name(dialog_id) / "manifest.json"
        if not manifest_path.is_file():
            errors.append(f"missing manifest: {manifest_path.relative_to(REPO)}")
            continue
        errors.extend(verify_manifest(manifest_path, require_zero_fallback=False))
        manifest = json.loads(manifest_path.read_text())
        for turn in manifest.get("turns", []):
            if turn.get("requested_emotion") != "neutral":
                n_non_neutral += 1
                if turn.get("fallback") is True:
                    n_fallback += 1

    fallback_rate = n_fallback / n_non_neutral if n_non_neutral else 0.0
    if fallback_rate > args.max_fallback_rate:
        errors.append(f"fallback_rate {fallback_rate:.4%} exceeds {args.max_fallback_rate:.2%}")

    print("=== Phase 5b Set C full verify ===")
    print(f"dialogs expected: {len(upstream)}")
    print(f"non-neutral turns: {n_non_neutral}")
    print(f"fallbacks: {n_fallback}")
    print(f"fallback_rate: {fallback_rate:.4%}")
    if errors:
        print(f"errors: {len(errors)}")
        for err in errors[:100]:
            print(f"  - {err}")
        return 1
    print("status: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
