"""Tests for Pydantic schemas."""

from __future__ import annotations

import json

import pytest
from pydantic import ValidationError

from medical_bench.schemas import (
    DatasetSource,
    Dialog,
    Gender,
    PatientDemographics,
    SpeakerRole,
    Split,
    Turn,
    age_to_bucket,
    parse_age,
    parse_gender,
)


def _make_dialog(turns: list[tuple[SpeakerRole, str, str]]) -> Dialog:
    return Dialog(
        dialog_id="x::train::0",
        source=DatasetSource.MTS_DIALOG,
        split=Split.TRAIN,
        source_row_index=0,
        upstream_id="0",
        turns=[
            Turn(index=i, speaker_role=role, speaker_id=sid, text=text)
            for i, (role, sid, text) in enumerate(turns)
        ],
        raw_dialogue="x",
    )


class TestTurn:
    def test_basic_turn(self) -> None:
        t = Turn(index=0, speaker_role=SpeakerRole.DOCTOR, speaker_id="doctor", text="hi")
        assert t.index == 0
        assert t.text == "hi"

    def test_negative_index_rejected(self) -> None:
        with pytest.raises(ValidationError):
            Turn(index=-1, speaker_role=SpeakerRole.DOCTOR, speaker_id="doctor", text="hi")

    def test_empty_text_rejected(self) -> None:
        with pytest.raises(ValidationError):
            Turn(index=0, speaker_role=SpeakerRole.DOCTOR, speaker_id="doctor", text="")

    def test_whitespace_only_text_rejected(self) -> None:
        with pytest.raises(ValidationError):
            Turn(index=0, speaker_role=SpeakerRole.DOCTOR, speaker_id="doctor", text="   ")

    def test_text_is_stripped(self) -> None:
        t = Turn(index=0, speaker_role=SpeakerRole.DOCTOR, speaker_id="doctor", text="  hi  ")
        assert t.text == "hi"

    def test_immutable(self) -> None:
        t = Turn(index=0, speaker_role=SpeakerRole.DOCTOR, speaker_id="doctor", text="hi")
        with pytest.raises(ValidationError):
            t.text = "bye"  # type: ignore[misc]


class TestDialog:
    def test_basic_dialog(self) -> None:
        d = _make_dialog(
            [
                (SpeakerRole.DOCTOR, "doctor", "what brings you in?"),
                (SpeakerRole.PATIENT, "patient", "chest pain"),
            ]
        )
        assert len(d.turns) == 2
        assert d.speaker_ids == ["doctor", "patient"]
        assert d.role_to_speaker_ids == {
            SpeakerRole.DOCTOR: ["doctor"],
            SpeakerRole.PATIENT: ["patient"],
        }
        assert d.word_count == 6  # "what brings you in?" (4) + "chest pain" (2)

    def test_empty_turns_rejected(self) -> None:
        with pytest.raises(ValidationError):
            Dialog(
                dialog_id="x::train::0",
                source=DatasetSource.MTS_DIALOG,
                split=Split.TRAIN,
                source_row_index=0,
                upstream_id="0",
                turns=[],
                raw_dialogue="x",
            )

    def test_multiple_doctors_distinguished(self) -> None:
        d = _make_dialog(
            [
                (SpeakerRole.DOCTOR, "doctor", "let me ask my colleague"),
                (SpeakerRole.DOCTOR, "doctor_2", "what's the bp reading?"),
                (SpeakerRole.PATIENT, "patient", "thanks"),
            ]
        )
        assert d.speaker_ids == ["doctor", "doctor_2", "patient"]
        assert d.role_to_speaker_ids[SpeakerRole.DOCTOR] == ["doctor", "doctor_2"]

    def test_json_roundtrip(self) -> None:
        d = _make_dialog(
            [
                (SpeakerRole.DOCTOR, "doctor", "hi"),
                (SpeakerRole.PATIENT, "patient", "hello"),
            ]
        )
        payload = d.model_dump_json()
        # Must be valid JSON (no Pydantic helpers leaking through).
        parsed = json.loads(payload)
        assert parsed["dialog_id"] == "x::train::0"
        assert parsed["turns"][0]["speaker_role"] == "doctor"
        assert parsed["upstream_id"] == "0"
        assert parsed["patient_demographics"]["gender"] == "unknown"
        d2 = Dialog.model_validate_json(payload)
        assert d2 == d


class TestPatientDemographics:
    def test_defaults(self) -> None:
        d = PatientDemographics()
        assert d.gender == Gender.UNKNOWN
        assert d.age is None
        assert d.age_bucket is None
        assert d.secondary_complaints == []

    def test_immutable(self) -> None:
        d = PatientDemographics(gender=Gender.FEMALE, age=50)
        with pytest.raises(ValidationError):
            d.age = 60  # type: ignore[misc]

    def test_age_range_validated(self) -> None:
        with pytest.raises(ValidationError):
            PatientDemographics(age=-1)
        with pytest.raises(ValidationError):
            PatientDemographics(age=200)


class TestParseGender:
    @pytest.mark.parametrize(
        "raw,expected",
        [
            ("male", Gender.MALE),
            ("Male", Gender.MALE),
            ("MALE", Gender.MALE),
            ("m", Gender.MALE),
            ("M", Gender.MALE),
            ("female", Gender.FEMALE),
            ("F", Gender.FEMALE),
            ("", Gender.UNKNOWN),
            (None, Gender.UNKNOWN),
            ("nonbinary", Gender.UNKNOWN),
            ("?", Gender.UNKNOWN),
        ],
    )
    def test_parses(self, raw: str | None, expected: Gender) -> None:
        assert parse_gender(raw) == expected


class TestParseAge:
    @pytest.mark.parametrize(
        "raw,expected",
        [
            ("50", 50),
            ("  62  ", 62),
            ("0", 0),
            ("130", 130),
            ("131", None),  # out of range
            ("-1", None),  # out of range
            ("fifty", None),  # non-numeric
            ("50-60", None),  # range string not supported
            ("", None),
            (None, None),
        ],
    )
    def test_parses(self, raw: str | None, expected: int | None) -> None:
        assert parse_age(raw) == expected


class TestAgeToBucket:
    @pytest.mark.parametrize(
        "age,expected",
        [
            (5, "child"),
            (12, "child"),
            (13, "teen"),
            (19, "teen"),
            (20, "adult"),
            (39, "adult"),
            (40, "middle"),
            (64, "middle"),
            (65, "senior"),
            (100, "senior"),
            (None, None),
        ],
    )
    def test_buckets(self, age: int | None, expected: str | None) -> None:
        assert age_to_bucket(age) == expected
