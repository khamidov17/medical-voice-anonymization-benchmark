"""Tests for ACI-bench loader."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from medical_bench.ingest.aci_bench import load_aci_bench
from medical_bench.schemas import DatasetSource, Gender, SpeakerRole, Split


def _write_fake_repo(
    tmp_path: Path,
    dialog_rows: list[dict[str, str]],
    meta_rows: list[dict[str, str]] | None = None,
) -> Path:
    """Create minimal aci-bench directory structure: data/challenge_data/{train.csv, train_metadata.csv}."""
    base = tmp_path / "data" / "challenge_data"
    base.mkdir(parents=True)

    train_path = base / "train.csv"
    with train_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["dataset", "encounter_id", "dialogue", "note"])
        w.writeheader()
        for r in dialog_rows:
            w.writerow(r)

    if meta_rows is not None:
        meta_path = base / "train_metadata.csv"
        meta_fields = [
            "dataset",
            "encounter_id",
            "id",
            "doctor_name",
            "patient_gender",
            "patient_age",
            "patient_firstname",
            "patient_familyname",
            "cc",
            "2nd_complaints",
        ]
        with meta_path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=meta_fields)
            w.writeheader()
            for r in meta_rows:
                w.writerow({k: r.get(k, "") for k in meta_fields})

    return tmp_path


def test_basic_dialog_with_metadata(tmp_path: Path) -> None:
    root = _write_fake_repo(
        tmp_path,
        dialog_rows=[
            {
                "dataset": "virtassist",
                "encounter_id": "D2N001",
                "dialogue": "[doctor] hi martha\n[patient] hi doc",
                "note": "CC: Annual exam.",
            }
        ],
        meta_rows=[
            {
                "dataset": "virtassist",
                "encounter_id": "D2N001",
                "patient_gender": "female",
                "patient_age": "50",
                "patient_firstname": "Martha",
                "cc": "annual exam",
                "2nd_complaints": "congestive heart failure;hypertension",
            }
        ],
    )
    dialogs = load_aci_bench(root, Split.TRAIN)
    assert len(dialogs) == 1
    d = dialogs[0]
    assert d.source == DatasetSource.ACI_BENCH
    # dialog_id uses encounter_id, not row index.
    assert d.upstream_id == "D2N001"
    assert d.dialog_id == "aci_bench::train::D2N001"
    assert d.note == "CC: Annual exam."

    # structured demographics, not raw strings.
    assert d.patient_demographics.gender == Gender.FEMALE
    assert d.patient_demographics.age == 50
    assert d.patient_demographics.age_bucket == "middle"
    assert d.patient_demographics.first_name == "Martha"
    assert d.patient_demographics.chief_complaint == "annual exam"
    assert d.patient_demographics.secondary_complaints == [
        "congestive heart failure",
        "hypertension",
    ]

    # Raw metadata still preserved for audit.
    assert d.metadata["encounter_id"] == "D2N001"
    assert d.metadata["patient_gender"] == "female"
    assert len(d.turns) == 2
    assert d.turns[0].speaker_role == SpeakerRole.DOCTOR
    assert d.turns[0].text == "hi martha"


def test_continuation_line_merged(tmp_path: Path) -> None:
    root = _write_fake_repo(
        tmp_path,
        dialog_rows=[
            {
                "dataset": "virtassist",
                "encounter_id": "D2N002",
                "dialogue": (
                    "[doctor] how are you today ?\n"
                    "[patient] doing alright\n"
                    "all right . any other questions for me ?"  # missing prefix
                ),
                "note": "n",
            }
        ],
        meta_rows=[],
    )
    dialogs = load_aci_bench(root, Split.TRAIN)
    d = dialogs[0]
    assert len(d.turns) == 2  # continuation merged into previous patient turn
    assert "any other questions" in d.turns[1].text
    assert any("merged into previous turn" in w for w in d.parse_warnings)


def test_patient_guest_role(tmp_path: Path) -> None:
    root = _write_fake_repo(
        tmp_path,
        dialog_rows=[
            {
                "dataset": "virtassist",
                "encounter_id": "D2N003",
                "dialogue": "[doctor] hi\n[patient] hi\n[patient_guest] hello doctor",
                "note": "n",
            }
        ],
        meta_rows=[],
    )
    dialogs = load_aci_bench(root, Split.TRAIN)
    d = dialogs[0]
    assert d.turns[2].speaker_role == SpeakerRole.PATIENT_GUEST


def test_missing_metadata_file_ok(tmp_path: Path) -> None:
    """If metadata file is absent entirely, dialog still parses with UNKNOWN demographics."""
    root = _write_fake_repo(
        tmp_path,
        dialog_rows=[
            {
                "dataset": "virtassist",
                "encounter_id": "D2N999",
                "dialogue": "[doctor] hi\n[patient] hi",
                "note": "n",
            }
        ],
        meta_rows=None,  # do not write metadata file
    )
    dialogs = load_aci_bench(root, Split.TRAIN)
    d = dialogs[0]
    assert "patient_gender" not in d.metadata
    assert d.metadata["encounter_id"] == "D2N999"
    assert d.patient_demographics.gender == Gender.UNKNOWN
    assert d.patient_demographics.age is None


def test_unknown_bracket_tag_treated_as_continuation(tmp_path: Path) -> None:
    """'[nurse]' / '[receptionist]' etc. are not crashes —
    they're continuation text appended to the previous turn."""
    root = _write_fake_repo(
        tmp_path,
        dialog_rows=[
            {
                "dataset": "virtassist",
                "encounter_id": "D2N004",
                "dialogue": (
                    "[doctor] who else was in the room?\n"
                    "[patient] just the nurse\n"
                    "[nurse] please follow up next month"  # was crash, now continuation
                ),
                "note": "n",
            }
        ],
        meta_rows=[],
    )
    dialogs = load_aci_bench(root, Split.TRAIN)
    d = dialogs[0]
    # [nurse] line gets merged into the previous patient turn as continuation.
    assert len(d.turns) == 2
    assert "[nurse]" in d.turns[1].text or "please follow up" in d.turns[1].text


def test_missing_metadata_for_encounter_warns(tmp_path: Path) -> None:
    """if metadata file exists but lacks this encounter, warn
    in parse_warnings rather than silently defaulting demographics."""
    root = _write_fake_repo(
        tmp_path,
        dialog_rows=[
            {
                "dataset": "virtassist",
                "encounter_id": "D2N999",
                "dialogue": "[doctor] hi\n[patient] hi",
                "note": "n",
            }
        ],
        meta_rows=[
            # Different encounter — D2N999 not present.
            {
                "dataset": "virtassist",
                "encounter_id": "D2N001",
                "patient_gender": "female",
                "patient_age": "50",
            }
        ],
    )
    dialogs = load_aci_bench(root, Split.TRAIN)
    d = dialogs[0]
    assert d.patient_demographics.gender == Gender.UNKNOWN
    assert d.patient_demographics.age is None
    assert any("D2N999" in w and "metadata" in w for w in d.parse_warnings)
