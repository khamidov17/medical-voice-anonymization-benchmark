"""ACI-bench corpus loader.

Upstream layout (https://github.com/wyim/aci-bench):
    data/challenge_data/
        train.csv                            (67 dialogs)
        train_metadata.csv                   (matching metadata)
        valid.csv                            (validation set)
        valid_metadata.csv
        clinicalnlp_taskB_test1.csv          (40 dialogs, test set 1)
        clinicalnlp_taskB_test1_metadata.csv
        ... (other test splits)

dialogue CSV columns: dataset, encounter_id, dialogue, note
- `dataset`: sub-corpus tag (virtassist, virtscribe, aci)
- `encounter_id`: stable id e.g. D2N001
- `dialogue`: multi-line, "[speaker] text" per line
- `note`: full clinical note (gold for summary eval)

metadata CSV columns: dataset, encounter_id, id, doctor_name, patient_gender,
patient_age, patient_firstname, patient_familyname, cc, 2nd_complaints
- We join on encounter_id and embed metadata in Dialog.metadata for Phase 2
  voice assignment (gender/age-appropriate voice selection).
"""

from __future__ import annotations

import csv
import logging
from pathlib import Path

from medical_bench.normalize import (
    UnknownSpeakerLabel,
    parse_aci_turn_line,
    normalize_speaker_label,
)
from medical_bench.schemas import (
    DatasetSource,
    Dialog,
    PatientDemographics,
    Split,
    Turn,
    age_to_bucket,
    parse_age,
    parse_gender,
)

logger = logging.getLogger(__name__)

csv.field_size_limit(10_000_000)


_SPLIT_FILES: dict[Split, tuple[str, str]] = {
    Split.TRAIN: ("train.csv", "train_metadata.csv"),
    Split.VALIDATION: ("valid.csv", "valid_metadata.csv"),
    Split.TEST: (
        "clinicalnlp_taskB_test1.csv",
        "clinicalnlp_taskB_test1_metadata.csv",
    ),
}


def load_aci_bench(root: Path, split: Split) -> list[Dialog]:
    """Load and parse one split of ACI-bench.

    Args:
        root: path to cloned aci-bench repo root (contains data/challenge_data/).
        split: which split to load.

    Returns:
        List of validated Dialog objects, in source-CSV order.
    """
    if split not in _SPLIT_FILES:
        raise ValueError(f"unsupported ACI-bench split: {split}")

    dlg_name, meta_name = _SPLIT_FILES[split]
    base = root / "data" / "challenge_data"
    dlg_path = base / dlg_name
    meta_path = base / meta_name

    if not dlg_path.is_file():
        raise FileNotFoundError(f"ACI-bench dialog CSV not found: {dlg_path}")

    metadata_by_encounter = _load_metadata(meta_path) if meta_path.is_file() else {}
    if not metadata_by_encounter:
        logger.warning("ACI-bench metadata not found at %s — proceeding without it", meta_path)

    dialogs: list[Dialog] = []
    with dlg_path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row_idx, row in enumerate(reader):
            dialog = _parse_row(row, row_idx, split, metadata_by_encounter)
            if dialog is not None:
                dialogs.append(dialog)

    logger.info(
        "ACI-bench %s: parsed %d dialogs from %s",
        split.value,
        len(dialogs),
        dlg_path.name,
    )
    return dialogs


def _load_metadata(meta_path: Path) -> dict[str, dict[str, str]]:
    """Load metadata CSV keyed by encounter_id."""
    out: dict[str, dict[str, str]] = {}
    with meta_path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            eid = row.get("encounter_id", "").strip()
            if eid:
                out[eid] = {k: (v or "").strip() for k, v in row.items()}
    return out


def _parse_row(
    row: dict[str, str],
    row_idx: int,
    split: Split,
    metadata_by_encounter: dict[str, dict[str, str]],
) -> Dialog | None:
    raw_dialogue = row.get("dialogue", "") or ""
    if not raw_dialogue.strip():
        logger.warning("ACI-bench row %d has empty dialogue, skipping", row_idx)
        return None

    encounter_id = (row.get("encounter_id") or "").strip()
    note = (row.get("note") or "").strip() or None

    turns: list[Turn] = []
    warnings: list[str] = []

    for line in raw_dialogue.split("\n"):
        if not line.strip():
            continue

        parsed = parse_aci_turn_line(line)
        if parsed is None:
            # Continuation line: in ACI-bench, missing-prefix lines almost
            # always represent the same speaker continuing. Merge into previous.
            if turns:
                last = turns[-1]
                merged_text = f"{last.text} {line.strip()}".strip()
                turns[-1] = last.model_copy(update={"text": merged_text})
                warnings.append(f"line-without-prefix merged into previous turn: {line[:60]!r}")
            else:
                warnings.append(f"orphan continuation line dropped: {line[:60]!r}")
            continue

        raw_label, text = parsed
        if not text.strip():
            warnings.append(f"empty turn body for speaker {raw_label!r}, dropping")
            continue

        try:
            role, speaker_id = normalize_speaker_label(raw_label)
        except UnknownSpeakerLabel as e:
            raise ValueError(
                f"ACI-bench row {row_idx} (encounter {encounter_id}): "
                f"cannot normalize speaker {raw_label!r}: {e}"
            ) from e

        turns.append(
            Turn(
                index=len(turns),
                speaker_role=role,
                speaker_id=speaker_id,
                text=text.strip(),
            )
        )

    if not turns:
        logger.warning("ACI-bench row %d produced no turns, skipping", row_idx)
        return None

    metadata: dict[str, str] = {
        "encounter_id": encounter_id,
        "dataset_tag": (row.get("dataset") or "").strip(),
    }

    # Build structured demographics from metadata when available; otherwise
    # leave default (UNKNOWN). We loudly warn if the dialog has an
    # encounter_id but no matching metadata row, so missing data does not
    # silently degrade Phase 2 voice assignment.
    demographics_meta: dict[str, str] = {}
    if encounter_id and metadata_by_encounter and encounter_id not in metadata_by_encounter:
        warnings.append(
            f"encounter_id {encounter_id!r} not found in metadata file — "
            f"demographics will default to UNKNOWN"
        )
        logger.warning(
            "ACI-bench encounter_id %r has no metadata entry (row %d)",
            encounter_id,
            row_idx,
        )
    if encounter_id in metadata_by_encounter:
        demographics_meta = metadata_by_encounter[encounter_id]
        for key in (
            "doctor_name",
            "patient_gender",
            "patient_age",
            "patient_firstname",
            "patient_familyname",
            "cc",
            "2nd_complaints",
        ):
            if demographics_meta.get(key):
                metadata[key] = demographics_meta[key]

    parsed_age = parse_age(demographics_meta.get("patient_age"))
    secondary_raw = (demographics_meta.get("2nd_complaints") or "").strip()
    secondary = [s.strip() for s in secondary_raw.split(";") if s.strip()] if secondary_raw else []
    demographics = PatientDemographics(
        gender=parse_gender(demographics_meta.get("patient_gender")),
        age=parsed_age,
        age_bucket=age_to_bucket(parsed_age),
        first_name=(demographics_meta.get("patient_firstname") or "").strip() or None,
        family_name=(demographics_meta.get("patient_familyname") or "").strip() or None,
        chief_complaint=(demographics_meta.get("cc") or "").strip() or None,
        secondary_complaints=secondary,
    )

    # Stable upstream ID. ACI-bench's encounter_id is unique per encounter
    # (e.g. "D2N001") and stable across releases.
    upstream_id = encounter_id or f"row{row_idx}"
    if not encounter_id:
        warnings.append(f"encounter_id empty, using fallback {upstream_id!r}")

    dialog_id = f"{DatasetSource.ACI_BENCH.value}::{split.value}::{upstream_id}"
    return Dialog(
        dialog_id=dialog_id,
        source=DatasetSource.ACI_BENCH,
        split=split,
        source_row_index=row_idx,
        upstream_id=upstream_id,
        turns=turns,
        section_header=None,
        section_text=None,
        note=note,
        patient_demographics=demographics,
        metadata=metadata,
        parse_warnings=warnings,
        raw_dialogue=raw_dialogue,
    )
