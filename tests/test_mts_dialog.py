"""Tests for MTS-Dialog loader. Uses synthetic CSVs so tests don't depend on
the upstream clone being present."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from medical_bench.ingest.mts_dialog import load_mts_dialog
from medical_bench.schemas import DatasetSource, SpeakerRole, Split


def _write_fake_repo(tmp_path: Path, rows: list[dict[str, str]]) -> Path:
    """Create the minimal MTS-Dialog directory structure with one training CSV."""
    main_dir = tmp_path / "Main-Dataset"
    main_dir.mkdir(parents=True)
    csv_path = main_dir / "MTS-Dialog-TrainingSet.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["ID", "section_header", "section_text", "dialogue"])
        w.writeheader()
        for r in rows:
            w.writerow(r)
    return tmp_path


def test_basic_two_speaker_dialog(tmp_path: Path) -> None:
    root = _write_fake_repo(
        tmp_path,
        [
            {
                "ID": "42",  # deliberately not 0 to verify upstream_id is used
                "section_header": "CC",
                "section_text": "Patient presents with chest pain.",
                "dialogue": "Doctor: What brings you in today?\nPatient: I have chest pain.",
            }
        ],
    )
    dialogs = load_mts_dialog(root, Split.TRAIN)
    assert len(dialogs) == 1
    d = dialogs[0]
    assert d.source == DatasetSource.MTS_DIALOG
    assert d.split == Split.TRAIN
    assert d.source_row_index == 0
    # dialog_id uses upstream ID, not row index.
    assert d.upstream_id == "42"
    assert d.dialog_id == "mts_dialog::train::42"
    assert d.section_header == "CC"
    assert d.section_text == "Patient presents with chest pain."
    assert d.note is None
    assert len(d.turns) == 2
    assert d.turns[0].speaker_role == SpeakerRole.DOCTOR
    assert d.turns[0].text == "What brings you in today?"
    assert d.turns[1].speaker_role == SpeakerRole.PATIENT


def test_multi_doctor_with_typo(tmp_path: Path) -> None:
    """Real-world row with Docotr_2 typo + Guest_family — must normalize cleanly."""
    root = _write_fake_repo(
        tmp_path,
        [
            {
                "ID": "1",
                "section_header": "GENHX",
                "section_text": "summary",
                "dialogue": (
                    "Doctor: let me ask my colleague.\n"
                    "Docotr_2: what's the chief complaint?\n"
                    "Patient: chest pain\n"
                    "Gest_family: he also has a fever"
                ),
            }
        ],
    )
    dialogs = load_mts_dialog(root, Split.TRAIN)
    assert len(dialogs) == 1
    d = dialogs[0]
    assert d.speaker_ids == ["doctor", "doctor_2", "patient", "guest_family"]
    assert d.role_to_speaker_ids[SpeakerRole.DOCTOR] == ["doctor", "doctor_2"]
    assert d.role_to_speaker_ids[SpeakerRole.GUEST_FAMILY] == ["guest_family"]
    # Both typos should have generated warnings.
    assert any("Docotr_2" in w for w in d.parse_warnings)
    assert any("Gest_family" in w for w in d.parse_warnings)


def test_continuation_line_merged_into_previous(tmp_path: Path) -> None:
    root = _write_fake_repo(
        tmp_path,
        [
            {
                "ID": "2",
                "section_header": "ROS",
                "section_text": "summary",
                "dialogue": (
                    "Doctor: How long has this been going on?\n"
                    "Patient: about three days\n"
                    "and getting worse"  # continuation
                ),
            }
        ],
    )
    dialogs = load_mts_dialog(root, Split.TRAIN)
    d = dialogs[0]
    assert len(d.turns) == 2
    assert d.turns[1].text == "about three days and getting worse"
    assert any("merged into previous turn" in w for w in d.parse_warnings)


def test_unknown_speaker_treated_as_continuation(tmp_path: Path) -> None:
    """lines starting with 'Unknown_Label:' are continuation text,
    not crashes. We orient toward MEDICAL-DIALOG REALISM: dialogue rows often
    contain prose like 'Medications: aspirin' or 'BP: 120/80' that must NOT
    blow up the loader.
    """
    root = _write_fake_repo(
        tmp_path,
        [
            {
                "ID": "3",
                "section_header": "ROS",
                "section_text": "summary",
                "dialogue": (
                    "Doctor: what medications are you on?\n"
                    "Patient: lisinopril and aspirin\n"
                    "Medications: lisinopril 20mg, aspirin 81mg\n"  # was crash, now continuation
                    "BP: 120/80"  # ditto
                ),
            }
        ],
    )
    dialogs = load_mts_dialog(root, Split.TRAIN)
    d = dialogs[0]
    # Both pseudo-speaker lines get merged into the previous (patient) turn.
    assert len(d.turns) == 2
    assert "Medications: lisinopril 20mg" in d.turns[1].text
    assert "BP: 120/80" in d.turns[1].text


def test_leading_whitespace_speaker_tag(tmp_path: Path) -> None:
    """a leading-space line must still parse as a turn."""
    root = _write_fake_repo(
        tmp_path,
        [
            {
                "ID": "4",
                "section_header": "CC",
                "section_text": "summary",
                "dialogue": "  Doctor: hello\n\tPatient: hi",
            }
        ],
    )
    dialogs = load_mts_dialog(root, Split.TRAIN)
    d = dialogs[0]
    assert len(d.turns) == 2
    assert d.turns[0].text == "hello"
    assert d.turns[1].text == "hi"


def test_empty_dialogue_skipped(tmp_path: Path) -> None:
    root = _write_fake_repo(
        tmp_path,
        [
            {"ID": "0", "section_header": "CC", "section_text": "x", "dialogue": ""},
            {
                "ID": "1",
                "section_header": "CC",
                "section_text": "y",
                "dialogue": "Doctor: hi\nPatient: bye",
            },
        ],
    )
    dialogs = load_mts_dialog(root, Split.TRAIN)
    # Row 0 is empty -> skipped. Row 1 is the only Dialog produced.
    assert len(dialogs) == 1
    # Row index preserved as the ORIGINAL CSV row, not the post-skip index.
    assert dialogs[0].source_row_index == 1
    # Upstream ID still pinned to the source CSV's ID column.
    assert dialogs[0].upstream_id == "1"
    assert dialogs[0].dialog_id == "mts_dialog::train::1"


def test_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_mts_dialog(tmp_path, Split.TRAIN)
