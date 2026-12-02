"""Speaker label normalization.

Maps the raw labels appearing in the upstream CSVs (with typos and
inconsistent capitalization) into a clean (SpeakerRole, speaker_id) pair.

The maps are exhaustive against the labels we observed in the data
(see audit in tests/test_normalize.py). Any unseen label raises
`UnknownSpeakerLabel` rather than silently bucketing — we want failures
loud so new label variants are caught immediately.
"""

from __future__ import annotations

import re

from medical_bench.schemas import SpeakerRole


class UnknownSpeakerLabel(ValueError):
    """Raised when a speaker label is not in the known-variants map."""


# Each entry: raw label (case-insensitive) -> (canonical SpeakerRole, canonical speaker_id).
# Numbered variants are normalized to a stable suffix scheme: "<role>", "<role>_2",
# "<role>_3", ... — never "<role>_1" (no suffix == implicit instance 1).
#
# Typos observed in MTS-Dialog (all corrected here):
#   - "Guest_clinican" -> guest_clinician (missing 'i')
#   - "Docotr_2"       -> doctor_2 (swapped letters)
#   - "Gest_family"    -> guest_family (missing 'u')
#   - "Guest_family2"  -> guest_family_2 (missing underscore)
_LABEL_MAP: dict[str, tuple[SpeakerRole, str]] = {
    # Doctors
    "doctor": (SpeakerRole.DOCTOR, "doctor"),
    "doctor_2": (SpeakerRole.DOCTOR, "doctor_2"),
    "docotr_2": (SpeakerRole.DOCTOR, "doctor_2"),  # typo fix
    # Patients
    "patient": (SpeakerRole.PATIENT, "patient"),
    # Guest clinicians
    "guest_clinician": (SpeakerRole.GUEST_CLINICIAN, "guest_clinician"),
    "guest_clinican": (SpeakerRole.GUEST_CLINICIAN, "guest_clinician"),  # typo fix
    # Guest family
    "guest_family": (SpeakerRole.GUEST_FAMILY, "guest_family"),
    "guest_family_1": (SpeakerRole.GUEST_FAMILY, "guest_family"),  # _1 collapses
    "guest_family_2": (SpeakerRole.GUEST_FAMILY, "guest_family_2"),
    "guest_family2": (SpeakerRole.GUEST_FAMILY, "guest_family_2"),  # typo fix
    "gest_family": (SpeakerRole.GUEST_FAMILY, "guest_family"),  # typo fix
    # ACI-bench specific
    "patient_guest": (SpeakerRole.PATIENT_GUEST, "patient_guest"),
}


def normalize_speaker_label(raw_label: str) -> tuple[SpeakerRole, str]:
    """Normalize a raw speaker label to (role, speaker_id).

    Case-insensitive. Whitespace is stripped. Raises UnknownSpeakerLabel
    if the label is not in the curated map.
    """
    if not raw_label or not raw_label.strip():
        raise UnknownSpeakerLabel("empty speaker label")
    key = raw_label.strip().lower()
    if key not in _LABEL_MAP:
        raise UnknownSpeakerLabel(f"unknown speaker label: {raw_label!r}")
    return _LABEL_MAP[key]


# Public alias used in tests to check coverage against observed variants.
KNOWN_SPEAKER_LABELS: frozenset[str] = frozenset(_LABEL_MAP.keys())


# ---------------------------------------------------------------------------
# Turn line parsing
# ---------------------------------------------------------------------------

# MTS-Dialog format: "Doctor: text here"
_MTS_TURN_RE = re.compile(r"^([A-Za-z_][A-Za-z_0-9]*):\s*(.*)$")

# ACI-bench format: "[doctor] text here"
_ACI_TURN_RE = re.compile(r"^\[([A-Za-z_][A-Za-z_0-9]*)\]\s*(.*)$")


def parse_mts_turn_line(line: str) -> tuple[str, str] | None:
    """Parse one MTS-Dialog line. Returns (raw_speaker_label, text) or None.

    Returns None if:
    - The line does not start with a 'Speaker:' prefix (continuation line), OR
    - The matched 'Speaker' looks like a label but is NOT in the known-speakers
      map (e.g. "Medications: aspirin", "BP: 120/80") — we treat these as
      continuation lines rather than crashing, since medical text routinely
      contains "Word: value" patterns that are not speaker turns.

    Leading/trailing whitespace on the line is tolerated.
    """
    stripped = line.strip()
    m = _MTS_TURN_RE.match(stripped)
    if not m:
        return None
    label = m.group(1)
    if label.lower() not in KNOWN_SPEAKER_LABELS:
        # Not a real speaker tag — treat as continuation text.
        return None
    return label, m.group(2)


def parse_aci_turn_line(line: str) -> tuple[str, str] | None:
    """Parse one ACI-bench line. Returns (raw_speaker_label, text) or None.

    Returns None on continuation lines. Bracketed tags are unambiguous in
    ACI-bench so we don't need the medical-colon disambiguation that MTS
    needs, but we do still gate on the known-speakers map so that any unseen
    bracket-tag (e.g. '[nurse]') becomes a continuation rather than a crash.
    Leading/trailing whitespace on the line is tolerated.
    """
    stripped = line.strip()
    m = _ACI_TURN_RE.match(stripped)
    if not m:
        return None
    label = m.group(1)
    if label.lower() not in KNOWN_SPEAKER_LABELS:
        return None
    return label, m.group(2)
