"""Tests for speaker label normalization."""

from __future__ import annotations

import pytest

from medical_bench.normalize import (
    KNOWN_SPEAKER_LABELS,
    UnknownSpeakerLabel,
    normalize_speaker_label,
    parse_aci_turn_line,
    parse_mts_turn_line,
)
from medical_bench.schemas import SpeakerRole


class TestNormalizeSpeakerLabel:
    """All raw labels observed in MTS-Dialog + ACI-bench must normalize cleanly."""

    @pytest.mark.parametrize(
        "raw,expected_role,expected_id",
        [
            # MTS-Dialog observed variants (verified against actual data audit)
            ("Doctor", SpeakerRole.DOCTOR, "doctor"),
            ("Patient", SpeakerRole.PATIENT, "patient"),
            ("Doctor_2", SpeakerRole.DOCTOR, "doctor_2"),
            ("Docotr_2", SpeakerRole.DOCTOR, "doctor_2"),  # typo
            ("Guest_family", SpeakerRole.GUEST_FAMILY, "guest_family"),
            ("Guest_family_1", SpeakerRole.GUEST_FAMILY, "guest_family"),  # _1 collapses
            ("Guest_family_2", SpeakerRole.GUEST_FAMILY, "guest_family_2"),
            ("Guest_family2", SpeakerRole.GUEST_FAMILY, "guest_family_2"),  # typo
            ("Gest_family", SpeakerRole.GUEST_FAMILY, "guest_family"),  # typo
            ("Guest_clinician", SpeakerRole.GUEST_CLINICIAN, "guest_clinician"),
            ("Guest_clinican", SpeakerRole.GUEST_CLINICIAN, "guest_clinician"),  # typo
            # ACI-bench observed variants
            ("doctor", SpeakerRole.DOCTOR, "doctor"),
            ("patient", SpeakerRole.PATIENT, "patient"),
            ("patient_guest", SpeakerRole.PATIENT_GUEST, "patient_guest"),
        ],
    )
    def test_known_labels(self, raw: str, expected_role: SpeakerRole, expected_id: str) -> None:
        role, sid = normalize_speaker_label(raw)
        assert role == expected_role
        assert sid == expected_id

    def test_case_insensitive(self) -> None:
        role1, sid1 = normalize_speaker_label("DOCTOR")
        role2, sid2 = normalize_speaker_label("doctor")
        assert role1 == role2
        assert sid1 == sid2

    def test_whitespace_tolerated(self) -> None:
        role, sid = normalize_speaker_label("  Doctor  ")
        assert role == SpeakerRole.DOCTOR
        assert sid == "doctor"

    def test_empty_raises(self) -> None:
        with pytest.raises(UnknownSpeakerLabel):
            normalize_speaker_label("")
        with pytest.raises(UnknownSpeakerLabel):
            normalize_speaker_label("   ")

    def test_unknown_label_raises(self) -> None:
        with pytest.raises(UnknownSpeakerLabel):
            normalize_speaker_label("Nurse")
        with pytest.raises(UnknownSpeakerLabel):
            normalize_speaker_label("Receptionist")


class TestParseMtsTurnLine:
    def test_basic(self) -> None:
        assert parse_mts_turn_line("Doctor: Hello there") == ("Doctor", "Hello there")

    def test_with_underscore_speaker(self) -> None:
        assert parse_mts_turn_line("Guest_family: hi") == ("Guest_family", "hi")

    def test_numbered_speaker(self) -> None:
        assert parse_mts_turn_line("Doctor_2: yes") == ("Doctor_2", "yes")

    def test_continuation_returns_none(self) -> None:
        assert parse_mts_turn_line("and then he said something more") is None

    def test_empty_text_after_colon(self) -> None:
        # Speaker tag but no body — still parses; caller decides what to do.
        assert parse_mts_turn_line("Doctor: ") == ("Doctor", "")

    def test_leading_whitespace_tolerated(self) -> None:
        """leading whitespace must not break parsing."""
        assert parse_mts_turn_line("  Doctor: hi") == ("Doctor", "hi")
        assert parse_mts_turn_line("\tPatient: yes") == ("Patient", "yes")

    @pytest.mark.parametrize(
        "line",
        [
            "Medications: aspirin, lisinopril",
            "BP: 120/80",
            "ECG: normal sinus rhythm",
            "Allergies: NKDA",
            "Diagnosis: hypertension",
            "Plan: continue current regimen",
            "Vitals: T 98.6, HR 72",
        ],
    )
    def test_medical_colon_treated_as_continuation(self, line: str) -> None:
        """'Word: value' patterns inside dialog text
        must be treated as continuation, NOT as unknown-speaker errors."""
        assert parse_mts_turn_line(line) is None


class TestParseAciTurnLine:
    def test_basic(self) -> None:
        assert parse_aci_turn_line("[doctor] hi there") == ("doctor", "hi there")

    def test_continuation_returns_none(self) -> None:
        assert parse_aci_turn_line("all right . any other questions for me ?") is None

    def test_only_tag(self) -> None:
        assert parse_aci_turn_line("[patient]") == ("patient", "")

    def test_leading_whitespace_tolerated(self) -> None:
        assert parse_aci_turn_line("  [doctor] hi") == ("doctor", "hi")
        assert parse_aci_turn_line("\t[patient] yes") == ("patient", "yes")

    def test_unknown_bracket_tag_treated_as_continuation(self) -> None:
        """'[nurse]' etc. must be continuation, not crash."""
        assert parse_aci_turn_line("[nurse] please follow up") is None
        assert parse_aci_turn_line("[receptionist] thank you") is None


def test_known_label_set_covers_every_real_world_variant() -> None:
    """Audit: the curated map covers every distinct label our analysis observed.

    This list is what we found by running `Counter` on both upstream corpora.
    Adding a new dataset or upstream re-release should trigger this test failure
    until the curator updates the map.
    """
    observed = {
        "doctor",
        "doctor_2",
        "docotr_2",
        "patient",
        "patient_guest",
        "guest_family",
        "guest_family_1",
        "guest_family_2",
        "guest_family2",
        "gest_family",
        "guest_clinician",
        "guest_clinican",
    }
    missing = observed - KNOWN_SPEAKER_LABELS
    assert not missing, f"observed labels not in curated map: {missing}"
