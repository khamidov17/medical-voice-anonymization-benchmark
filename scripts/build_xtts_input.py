"""Convert primock57 and fareez2022 upstream JSONL to synth input format.

Reads:
    data/processed/primock57_upstream.jsonl
    data/processed/fareez2022_upstream.jsonl

Writes:
    data/processed/primock57_xtts_input.jsonl
    data/processed/fareez2022_xtts_input.jsonl

Both upstream files already have per-turn speaker_id/speaker_role/text/index.
This script:
  1. Prefixes dialog_id with source name ("primock57::..." / "fareez2022::...")
  2. Adds a "source" field
  3. Merges consecutive same-speaker turns (annotation-split lines are common in real transcripts)
  4. Re-indexes turns after merge
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("build_xtts_input")

REPO = Path(__file__).resolve().parent.parent
PROCESSED = REPO / "data" / "processed"

DATASETS = {
    "primock57": PROCESSED / "primock57_upstream.jsonl",
    "fareez2022": PROCESSED / "fareez2022_upstream.jsonl",
}


def merge_consecutive_turns(turns: list[dict]) -> list[dict]:
    """Merge consecutive turns from the same speaker into one turn.

    Real transcripts often split a single speaker's speech across multiple
    annotation segments. Merging gives TTS cleaner, more natural utterances.
    """
    if not turns:
        return turns
    merged: list[dict] = []
    for t in turns:
        if merged and merged[-1]["speaker_id"] == t["speaker_id"]:
            prev = merged[-1]
            sep = " " if prev["text"].rstrip() and not prev["text"].rstrip().endswith("-") else ""
            prev["text"] = prev["text"].rstrip() + sep + t["text"].strip()
            if "end_s" in t:
                prev["end_s"] = t["end_s"]
        else:
            merged.append(dict(t))
    for i, t in enumerate(merged):
        t["index"] = i
    return merged


def convert_dataset(source: str, input_path: Path, output_path: Path, merge: bool) -> int:
    if not input_path.is_file():
        log.error("input not found: %s", input_path)
        return 0

    n = 0
    with input_path.open() as fin, output_path.open("w") as fout:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            orig_id = rec["dialog_id"]
            turns = rec.get("turns", [])

            if merge:
                turns = merge_consecutive_turns(turns)

            turns_out = [
                {
                    "index": t["index"],
                    "speaker_id": t["speaker_id"],
                    "speaker_role": t["speaker_role"],
                    "text": t["text"].strip(),
                }
                for t in turns
                if t.get("text", "").strip()
            ]

            if not turns_out:
                log.warning("dialog %s has no text turns after filtering — skipping", orig_id)
                continue

            out = {
                "dialog_id": f"{source}::{orig_id}",
                "source": source,
                "orig_dialog_id": orig_id,
                "turns": turns_out,
            }
            fout.write(json.dumps(out) + "\n")
            n += 1

    log.info("%s: wrote %d dialogs -> %s", source, n, output_path)
    return n


def main() -> int:
    parser = argparse.ArgumentParser(description="Build XTTS synth input JSONLs.")
    parser.add_argument("--no-merge", action="store_true",
                        help="Disable consecutive same-speaker turn merging")
    parser.add_argument("--processed-dir", type=Path, default=PROCESSED)
    args = parser.parse_args()

    merge = not args.no_merge
    processed = args.processed_dir

    total = 0
    for source, input_path in DATASETS.items():
        input_path = processed / input_path.name
        output_path = processed / f"{source}_xtts_input.jsonl"
        total += convert_dataset(source, input_path, output_path, merge)

    log.info("total: %d dialogs written", total)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
