"""Inspect failing turn texts to diagnose why padding didn't help.

Usage:
    python scripts/inspect_failures.py
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Iterable

REPO = Path(__file__).resolve().parent.parent
PROCESSED = REPO / "data" / "processed"


def find_dialog(dialog_id: str) -> dict:
    src = dialog_id.split("::")[0]
    split = dialog_id.split("::")[1]
    path = PROCESSED / f"{src}_{split}.jsonl"
    with path.open() as f:
        for line in f:
            d = json.loads(line)
            if d["dialog_id"] == dialog_id:
                return d
    raise KeyError(dialog_id)


def failing_turn_indices_from_logs(dialog_id: str) -> list[int]:
    """Scan all 6 GPU logs for 'ERROR turn N of <dialog_id>' lines."""
    out: list[int] = []
    pattern = re.compile(rf"ERROR turn (\d+) of {re.escape(dialog_id)} failed")
    for i in range(6):
        log = PROCESSED / "set_a" / "_logs" / f"gpu_{i}.log"
        if not log.is_file():
            continue
        for line in log.open():
            m = pattern.search(line)
            if m:
                out.append(int(m.group(1)))
    return sorted(set(out))


def main() -> int:
    # Find every dialog without a manifest.
    with (PROCESSED / "voice_assignments.jsonl").open() as f:
        plans = [json.loads(l) for l in f]
    missing = []
    for p in plans:
        sub = p["dialog_id"].replace("::", "__")
        if not (PROCESSED / "set_a" / sub / "manifest.json").is_file():
            missing.append(p["dialog_id"])

    print(f"Missing manifests: {len(missing)}")
    for did in missing:
        dialog = find_dialog(did)
        failing_idx = failing_turn_indices_from_logs(did)
        print(f"\n=== {did} (total turns: {len(dialog['turns'])}) ===")
        print(f"   failing turn indices from logs: {failing_idx}")
        for idx in failing_idx:
            if idx < len(dialog["turns"]):
                t = dialog["turns"][idx]
                print(f"   turn {idx:3d} role={t['speaker_role']:10s} chars={len(t['text']):3d}: {t['text']!r}")
        # Also show ultra-short turns in case there's something we missed
        ultra_short = [t for t in dialog["turns"] if len(t["text"].strip()) < 15]
        if ultra_short:
            print(f"   (all ultra-short turns in this dialog, <15 chars:)")
            for t in ultra_short:
                print(f"     turn {t['index']:3d}: {t['text']!r}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
