"""Core data schemas for the medical voice anonymization benchmark.

Design notes:
- `SpeakerRole` is the abstract role used for voice pool assignment (Phase 2).
- `speaker_id` is a per-dialog instance label. A dialog with two doctors will have
  two distinct `speaker_id`s ("doctor", "doctor_2") but both map to
  `SpeakerRole.DOCTOR`. This separation is what enables consistent per-instance
  voice assignment without losing the role-level abstraction.
- Lossless ingestion: every Dialog retains `raw_dialogue` + `source_row_index`
  so any downstream stage can re-verify against the upstream CSV.
"""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator


class SpeakerRole(str, Enum):
    """Abstract speaker role for voice pool assignment.

    Numbered variants (e.g. doctor_2, guest_family_1) collapse to the same role
    because they represent the same TYPE of speaker, just a different instance
    within a given dialog. Instance distinction is preserved via `speaker_id`.
    """

    DOCTOR = "doctor"
    PATIENT = "patient"
    GUEST_CLINICIAN = "guest_clinician"
    GUEST_FAMILY = "guest_family"
    PATIENT_GUEST = "patient_guest"


class DatasetSource(str, Enum):
    MTS_DIALOG = "mts_dialog"
    ACI_BENCH = "aci_bench"


class Split(str, Enum):
    TRAIN = "train"
    VALIDATION = "validation"
    TEST = "test"


class Gender(str, Enum):
    MALE = "male"
    FEMALE = "female"
    UNKNOWN = "unknown"


class PatientDemographics(BaseModel):
    """Structured patient demographics, parsed from upstream metadata strings.

    Populated for ACI-bench (which ships per-encounter metadata); always
    `gender=UNKNOWN` and `age=None` for MTS-Dialog. Phase 2 uses these
    fields to pick demographically-appropriate TTS reference voices.
    """

    model_config = ConfigDict(frozen=True)

    gender: Gender = Gender.UNKNOWN
    age: int | None = Field(default=None, ge=0, le=130)
    age_bucket: str | None = Field(
        default=None,
        description="Coarse bucket for voice-pool matching: child/teen/adult/middle/senior",
    )
    first_name: str | None = None
    family_name: str | None = None
    chief_complaint: str | None = None
    secondary_complaints: list[str] = Field(default_factory=list)


class Turn(BaseModel):
    """A single conversational turn."""

    model_config = ConfigDict(frozen=True)

    index: int = Field(ge=0, description="0-based position within the dialog")
    speaker_role: SpeakerRole
    speaker_id: str = Field(
        min_length=1,
        description="Per-dialog instance id, e.g. 'doctor', 'doctor_2', 'guest_family_1'. "
        "Multiple turns from the same id receive the same TTS voice.",
    )
    text: str = Field(min_length=1)

    @field_validator("text")
    @classmethod
    def _strip_text(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("turn text cannot be empty after strip")
        return v


class Dialog(BaseModel):
    """A full multi-turn dialog with all metadata needed for downstream phases."""

    model_config = ConfigDict(frozen=True)

    dialog_id: str = Field(
        min_length=1,
        description=(
            "Globally unique id: '<source>::<split>::<stable_upstream_id>'. "
            "Stable across CSV row reordering/filtering — derives from the "
            "upstream stable identifier (MTS-Dialog 'ID' column, ACI-bench "
            "'encounter_id'), NOT from the source row index. Used as the "
            "primary key for downstream audio filenames, voice-assignment "
            "caches, anonymization outputs, and evaluation manifests."
        ),
    )
    source: DatasetSource
    split: Split
    source_row_index: int = Field(
        ge=0,
        description=(
            "Original 0-based row index in the upstream CSV. Audit trail only "
            "— do NOT use as a key (use dialog_id instead)."
        ),
    )
    upstream_id: str = Field(
        min_length=1,
        description=(
            "Stable id from the upstream corpus (MTS-Dialog 'ID' value, "
            "ACI-bench 'encounter_id' value). Used to build dialog_id."
        ),
    )
    turns: list[Turn] = Field(min_length=1)

    # Summary/note ground truth (one or the other will be present)
    section_header: str | None = Field(
        default=None,
        description="MTS-Dialog only: SOAP section type (e.g. 'GENHX', 'CC', 'ROS')",
    )
    section_text: str | None = Field(
        default=None,
        description="MTS-Dialog only: reference summary for the section",
    )
    note: str | None = Field(
        default=None,
        description="ACI-bench only: full clinical note (SOAP)",
    )

    # Structured patient demographics — drives Phase 2 voice assignment.
    # Always present (may be all-None for MTS-Dialog).
    patient_demographics: PatientDemographics = Field(default_factory=PatientDemographics)

    # Raw upstream metadata, kept for audit / unanticipated downstream uses.
    metadata: dict[str, Any] = Field(default_factory=dict)

    # Per-dialog warnings encountered during parsing (e.g. continuation lines,
    # typo-normalized speakers). Useful for debugging without polluting logs.
    parse_warnings: list[str] = Field(default_factory=list)

    # Lossless audit trail
    raw_dialogue: str

    @property
    def speaker_ids(self) -> list[str]:
        """Ordered list of unique speaker_ids in turn order."""
        seen: list[str] = []
        for t in self.turns:
            if t.speaker_id not in seen:
                seen.append(t.speaker_id)
        return seen

    @property
    def role_to_speaker_ids(self) -> dict[SpeakerRole, list[str]]:
        """Map each role to the list of distinct speaker_ids playing that role."""
        out: dict[SpeakerRole, list[str]] = {}
        for sid in self.speaker_ids:
            role = next(t.speaker_role for t in self.turns if t.speaker_id == sid)
            out.setdefault(role, []).append(sid)
        return out

    @property
    def word_count(self) -> int:
        return sum(len(t.text.split()) for t in self.turns)


def parse_gender(raw: str | None) -> Gender:
    """Normalize a raw gender string to a Gender enum."""
    if not raw:
        return Gender.UNKNOWN
    v = raw.strip().lower()
    if v in {"m", "male"}:
        return Gender.MALE
    if v in {"f", "female"}:
        return Gender.FEMALE
    return Gender.UNKNOWN


def age_to_bucket(age: int | None) -> str | None:
    """Coarse age bucket for voice-pool matching.

    Buckets are chosen to mirror typical LibriTTS speaker age distributions
    while remaining medically meaningful. Returns None if age is None.
    """
    if age is None:
        return None
    if age < 13:
        return "child"
    if age < 20:
        return "teen"
    if age < 40:
        return "adult"
    if age < 65:
        return "middle"
    return "senior"


def parse_age(raw: str | None) -> int | None:
    """Best-effort parse of an upstream age string to int.

    ACI-bench ships ages as either plain ints ("50") or occasionally
    ranges/qualifiers. We only accept clean ints; anything else returns None.
    """
    if not raw:
        return None
    v = raw.strip()
    if not v:
        return None
    try:
        n = int(v)
    except ValueError:
        return None
    if n < 0 or n > 130:
        return None
    return n
