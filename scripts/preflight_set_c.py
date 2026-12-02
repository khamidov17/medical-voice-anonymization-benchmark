"""Phase 5b Set C preflight gates.

Runs before synthesis and exits non-zero if corpus inputs are incomplete or
misaligned.
"""

from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

from medical_bench.emotion.instructions import EMOTION_TO_INSTRUCTION  # noqa: E402
from medical_bench.emotion.labels import ALLOWED_LABELS  # noqa: E402
from synth_set_c import dialog_dir_name, load_all_upstream, load_voice_plans  # noqa: E402

PROCESSED = REPO / "data" / "processed"
LABEL_DIR = PROCESSED / "emotion_labels"
SET_A = PROCESSED / "set_a"


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def main() -> int:
    upstream = load_all_upstream(PROCESSED)
    voice_plans = load_voice_plans(PROCESSED / "voice_assignments.jsonl")
    failures: dict[str, list[str]] = defaultdict(list)
    coverage = Counter()
    emotions_seen = Counter()

    for dialog_id, row in upstream.items():
        coverage[f"{row['source']}::{row['split']}"] += 1
        dialog_dir = dialog_dir_name(dialog_id)
        label_path = LABEL_DIR / f"{dialog_dir}.json"
        set_a_manifest_path = SET_A / dialog_dir / "manifest.json"

        if dialog_id not in voice_plans:
            failures[dialog_id].append("missing voice assignment")

        if not label_path.is_file():
            failures[dialog_id].append(f"missing label file: {label_path.relative_to(REPO)}")
            continue
        if not set_a_manifest_path.is_file():
            failures[dialog_id].append(f"missing Set A manifest: {set_a_manifest_path.relative_to(REPO)}")
            continue

        try:
            labels = _load_json(label_path)
            set_a = _load_json(set_a_manifest_path)
        except Exception as exc:
            failures[dialog_id].append(f"failed to load json: {exc}")
            continue

        label_turns = labels.get("turns", [])
        upstream_turns = row.get("turns", [])
        if len(label_turns) != len(upstream_turns):
            failures[dialog_id].append(f"label/upstream turn count mismatch {len(label_turns)} != {len(upstream_turns)}")

        for i, (label_turn, upstream_turn) in enumerate(zip(label_turns, upstream_turns)):
            if label_turn.get("text") != upstream_turn.get("text"):
                failures[dialog_id].append(f"turn {i}: label text != upstream text")
            if label_turn.get("index") != upstream_turn.get("index"):
                failures[dialog_id].append(f"turn {i}: label index != upstream index")
            emotion = label_turn.get("emotion")
            emotions_seen[str(emotion)] += 1
            if emotion not in ALLOWED_LABELS:
                failures[dialog_id].append(f"turn {i}: invalid emotion {emotion!r}")
            elif emotion != "neutral" and emotion not in EMOTION_TO_INSTRUCTION:
                failures[dialog_id].append(f"turn {i}: no instruction for emotion {emotion!r}")

        for turn in set_a.get("turns", []):
            wav_path = REPO / turn.get("wav_path", "")
            if not wav_path.is_file():
                failures[dialog_id].append(f"missing Set A wav: {turn.get('wav_path')}")

    print("=== Phase 5b Set C preflight ===")
    print(f"dialogs checked: {len(upstream)}")
    print(f"dialogs with failures: {len(failures)}")
    print("per-corpus coverage:")
    for key in sorted(coverage):
        print(f"  {key}: {coverage[key]}")
    print("emotion labels seen:")
    for key in sorted(emotions_seen):
        print(f"  {key}: {emotions_seen[key]}")
    if failures:
        print("failures:")
        for dialog_id in sorted(failures):
            print(f"  {dialog_id}: {len(failures[dialog_id])} failure(s)")
            for msg in failures[dialog_id][:5]:
                print(f"    - {msg}")
            if len(failures[dialog_id]) > 5:
                print(f"    - ... {len(failures[dialog_id]) - 5} more")
        return 1
    print("status: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
