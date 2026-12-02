"""CLI: run dataset ingestion and write cleaned dialogs to JSONL.

Usage:
    python scripts/run_ingest.py \
        --mts-dialog-root data/MTS-Dialog \
        --aci-bench-root  data/aci-bench  \
        --output-dir      data/processed

Outputs (one JSONL per <source>_<split>):
    data/processed/mts_dialog_train.jsonl
    data/processed/mts_dialog_validation.jsonl
    data/processed/mts_dialog_test.jsonl
    data/processed/aci_bench_train.jsonl
    data/processed/aci_bench_validation.jsonl
    data/processed/aci_bench_test.jsonl

Each line is a `Dialog` JSON object (Pydantic .model_dump_json()).
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

# Make `medical_bench` importable when run as a script.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from medical_bench.ingest import load_aci_bench, load_mts_dialog  # noqa: E402
from medical_bench.schemas import Dialog, Split  # noqa: E402


def _setup_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


def _write_jsonl(dialogs: list[Dialog], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for d in dialogs:
            f.write(d.model_dump_json() + "\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Ingest medical dialog datasets.")
    parser.add_argument(
        "--mts-dialog-root",
        type=Path,
        default=Path("data/MTS-Dialog"),
        help="Path to cloned MTS-Dialog repo root.",
    )
    parser.add_argument(
        "--aci-bench-root",
        type=Path,
        default=Path("data/aci-bench"),
        help="Path to cloned aci-bench repo root.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/processed"),
        help="Where to write the JSONL outputs.",
    )
    parser.add_argument(
        "--only",
        choices=["mts_dialog", "aci_bench"],
        default=None,
        help="If set, only ingest this dataset.",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        default=True,
        help="Fail non-zero if any requested split file is missing (default: True). "
        "Pass --no-strict to downgrade missing-file errors to warnings.",
    )
    parser.add_argument(
        "--no-strict",
        action="store_false",
        dest="strict",
    )
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)

    _setup_logging(args.verbose)
    log = logging.getLogger("ingest")

    output_dir: Path = args.output_dir
    total_dialogs = 0
    total_turns = 0
    missing_files: list[str] = []

    if args.only in (None, "mts_dialog"):
        for split in (Split.TRAIN, Split.VALIDATION, Split.TEST):
            try:
                dialogs = load_mts_dialog(args.mts_dialog_root, split)
            except FileNotFoundError as e:
                missing_files.append(f"mts_dialog/{split.value}: {e}")
                log.warning("skipping mts_dialog %s: %s", split.value, e)
                continue
            out_path = output_dir / f"mts_dialog_{split.value}.jsonl"
            _write_jsonl(dialogs, out_path)
            n_turns = sum(len(d.turns) for d in dialogs)
            total_dialogs += len(dialogs)
            total_turns += n_turns
            log.info("wrote %d dialogs (%d turns) -> %s", len(dialogs), n_turns, out_path)

    if args.only in (None, "aci_bench"):
        for split in (Split.TRAIN, Split.VALIDATION, Split.TEST):
            try:
                dialogs = load_aci_bench(args.aci_bench_root, split)
            except FileNotFoundError as e:
                missing_files.append(f"aci_bench/{split.value}: {e}")
                log.warning("skipping aci_bench %s: %s", split.value, e)
                continue
            out_path = output_dir / f"aci_bench_{split.value}.jsonl"
            _write_jsonl(dialogs, out_path)
            n_turns = sum(len(d.turns) for d in dialogs)
            total_dialogs += len(dialogs)
            total_turns += n_turns
            log.info("wrote %d dialogs (%d turns) -> %s", len(dialogs), n_turns, out_path)

    log.info("DONE: %d dialogs, %d turns total", total_dialogs, total_turns)

    if missing_files:
        log.error("missing files (%d):", len(missing_files))
        for m in missing_files:
            log.error("  %s", m)
        if args.strict:
            log.error("strict mode: exiting non-zero. pass --no-strict to ignore.")
            return 2

    if total_dialogs == 0:
        log.error("no dialogs ingested — refusing to report success")
        return 3

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
