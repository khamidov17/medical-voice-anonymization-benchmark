"""MTS-Dialog corpus loader.

Upstream layout (https://github.com/abachaa/MTS-Dialog):
    Main-Dataset/
        MTS-Dialog-TrainingSet.csv                       (1201 dialogs)
        MTS-Dialog-ValidationSet.csv                     (100 dialogs)
        MTS-Dialog-TestSet-1-MEDIQA-Chat-2023.csv        (200 dialogs)
        MTS-Dialog-TestSet-2-MEDIQA-Sum-2023.csv         (200 dialogs)

CSV columns: ID, section_header, section_text, dialogue
- `section_header`: SOAP-style section code (GENHX, CC, ROS, ...)
- `section_text`: the reference SUMMARY for that section (gold for summary eval)
- `dialogue`: multi-line, "Speaker: text" per line
"""

from __future__ import annotations

import csv
import logging
from pathlib import Path

from medical_bench.normalize import (
    UnknownSpeakerLabel,
    parse_mts_turn_line,
    normalize_speaker_label,
)
from medical_bench.schemas import DatasetSource, Dialog, Split, Turn

logger = logging.getLogger(__name__)


# Bump csv field size limit — dialogue cells can be large.
csv.field_size_limit(10_000_000)


_SPLIT_FILES: dict[Split, str] = {
    Split.TRAIN: "MTS-Dialog-TrainingSet.csv",
    Split.VALIDATION: "MTS-Dialog-ValidationSet.csv",
    # We use TestSet-2 (Sum-2023) as our canonical test set since it pairs
    # dialogues with the summarization ground truth we will evaluate against.
    Split.TEST: "MTS-Dialog-TestSet-2-MEDIQA-Sum-2023.csv",
}


def load_mts_dialog(root: Path, split: Split) -> list[Dialog]:
    """Load and parse one split of MTS-Dialog.

    Args:
        root: path to the cloned MTS-Dialog repo root (contains Main-Dataset/).
        split: which split to load.

    Returns:
        List of validated Dialog objects, in source-CSV order.

    Raises:
        FileNotFoundError: if the expected CSV is missing.
        ValueError: on rows we cannot parse at all (after normalization attempts).
    """
    if split not in _SPLIT_FILES:
        raise ValueError(f"unsupported MTS-Dialog split: {split}")

    csv_path = root / "Main-Dataset" / _SPLIT_FILES[split]
    if not csv_path.is_file():
        raise FileNotFoundError(f"MTS-Dialog CSV not found: {csv_path}")

    dialogs: list[Dialog] = []
    with csv_path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row_idx, row in enumerate(reader):
            dialog = _parse_row(row, row_idx, split)
            if dialog is not None:
                dialogs.append(dialog)

    logger.info(
        "MTS-Dialog %s: parsed %d dialogs from %s",
        split.value,
        len(dialogs),
        csv_path.name,
    )
    return dialogs


def _parse_row(row: dict[str, str], row_idx: int, split: Split) -> Dialog | None:
    raw_dialogue = row.get("dialogue", "") or ""
    if not raw_dialogue.strip():
        logger.warning("MTS-Dialog row %d has empty dialogue, skipping", row_idx)
        return None

    turns: list[Turn] = []
    warnings: list[str] = []
    current_role = None
    current_id = None

    for line in raw_dialogue.split("\n"):
        if not line.strip():
            continue

        parsed = parse_mts_turn_line(line)
        if parsed is None:
            # Continuation line: append to previous turn's text.
            if turns:
                last = turns[-1]
                merged_text = f"{last.text} {line.strip()}".strip()
                turns[-1] = last.model_copy(update={"text": merged_text})
                warnings.append(f"line-without-prefix merged into previous turn: {line[:60]!r}")
            else:
                warnings.append(f"orphan continuation line dropped (no previous turn): {line[:60]!r}")
            continue

        raw_label, text = parsed
        if not text.strip():
            # Speaker tag but no content — drop, log.
            warnings.append(f"empty turn body for speaker {raw_label!r}, dropping")
            continue

        try:
            role, speaker_id = normalize_speaker_label(raw_label)
        except UnknownSpeakerLabel as e:
            # Unknown labels are not silently dropped — they raise.
            raise ValueError(
                f"MTS-Dialog row {row_idx}: cannot normalize speaker {raw_label!r}: {e}"
            ) from e

        if raw_label.lower() != speaker_id and raw_label.lower() not in {speaker_id, role.value}:
            warnings.append(f"normalized speaker {raw_label!r} -> {speaker_id!r}")

        turns.append(
            Turn(
                index=len(turns),
                speaker_role=role,
                speaker_id=speaker_id,
                text=text.strip(),
            )
        )
        current_role, current_id = role, speaker_id

    if not turns:
        logger.warning("MTS-Dialog row %d produced no turns, skipping", row_idx)
        return None

    # Use upstream stable ID rather than row index so dialog_id survives
    # CSV reordering / filtering. Fall back to row index only if the upstream
    # ID column is empty (shouldn't happen on real data but we don't crash).
    upstream_id = (row.get("ID") or "").strip()
    if not upstream_id:
        upstream_id = f"row{row_idx}"
        warnings.append(f"upstream ID column empty, using fallback {upstream_id!r}")

    dialog_id = f"{DatasetSource.MTS_DIALOG.value}::{split.value}::{upstream_id}"
    return Dialog(
        dialog_id=dialog_id,
        source=DatasetSource.MTS_DIALOG,
        split=split,
        source_row_index=row_idx,
        upstream_id=upstream_id,
        turns=turns,
        section_header=(row.get("section_header") or "").strip() or None,
        section_text=(row.get("section_text") or "").strip() or None,
        note=None,
        # MTS-Dialog ships no patient demographics, so this stays at defaults
        # (gender=UNKNOWN, age=None). Phase 2 voice assignment will sample
        # uniformly from the donor pool for MTS dialogs.
        metadata={"csv_id": upstream_id},
        parse_warnings=warnings,
        raw_dialogue=raw_dialogue,
    )
