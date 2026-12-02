"""CLI: print corpus statistics from the JSONL outputs of run_ingest.py.

Reports per-split:
  - dialog count
  - turn count (min/median/mean/max per dialog)
  - word count (min/median/mean/max per dialog)
  - speaker role distribution
  - unique speaker_ids per dialog (distribution)
  - parse warnings count

Usage:
    python scripts/stats.py --processed-dir data/processed
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from medical_bench.schemas import Dialog  # noqa: E402


def _stats(vals: list[int]) -> str:
    if not vals:
        return "n/a"
    return (
        f"min={min(vals)} med={int(statistics.median(vals))} "
        f"mean={statistics.mean(vals):.1f} max={max(vals)}"
    )


def report_file(jsonl_path: Path) -> None:
    if not jsonl_path.is_file():
        print(f"[skip] {jsonl_path} not found")
        return

    dialogs: list[Dialog] = []
    with jsonl_path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            dialogs.append(Dialog.model_validate_json(line))

    if not dialogs:
        print(f"[empty] {jsonl_path}")
        return

    turn_counts = [len(d.turns) for d in dialogs]
    word_counts = [d.word_count for d in dialogs]
    distinct_speakers = [len(d.speaker_ids) for d in dialogs]
    role_distribution: Counter[str] = Counter()
    for d in dialogs:
        for t in d.turns:
            role_distribution[t.speaker_role.value] += 1
    n_warned = sum(1 for d in dialogs if d.parse_warnings)

    print(f"\n=== {jsonl_path.name} ===")
    print(f"  dialogs:           {len(dialogs)}")
    print(f"  turns / dialog:    {_stats(turn_counts)}")
    print(f"  words / dialog:    {_stats(word_counts)}")
    print(f"  speakers / dialog: {_stats(distinct_speakers)}")
    print(f"  role distribution:")
    for role, count in role_distribution.most_common():
        print(f"      {role:<24} {count}")
    print(f"  dialogs with parse warnings: {n_warned} / {len(dialogs)}")

    # Estimated TTS audio duration (assuming 150 wpm conversational rate).
    total_words = sum(word_counts)
    est_minutes = total_words / 150.0
    print(f"  total words:       {total_words}")
    print(f"  est audio @150wpm: {est_minutes:.1f} min ({est_minutes/60:.2f} h)")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Corpus statistics report.")
    parser.add_argument(
        "--processed-dir",
        type=Path,
        default=Path("data/processed"),
        help="Directory containing the JSONL outputs of run_ingest.py.",
    )
    args = parser.parse_args(argv)

    for name in (
        "mts_dialog_train.jsonl",
        "mts_dialog_validation.jsonl",
        "mts_dialog_test.jsonl",
        "aci_bench_train.jsonl",
        "aci_bench_validation.jsonl",
        "aci_bench_test.jsonl",
    ):
        report_file(args.processed_dir / name)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
