"""RTTM (Rich Transcription Time Marked) writer for Set B.

Format (plan §2):

    SPEAKER {dialog_id} 1 {start_s:.3f} {duration_s:.3f} <NA> <NA> {speaker_id} <NA> <NA>

Three-decimal-second precision is the DIHARD III convention and matches
what every downstream diarization tool (pyannote, dscore, md-eval.pl)
expects. The sample-accurate truth lives in `timing.json`; RTTM is the
"diarization-compatible export" view of the same data.

We deliberately do NOT bring in `pyannote.core` at runtime: writing the
fixed format is 10 lines of f-string. Tests `optionally` import it for
round-trip validation only.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class RTTMRow:
    """One RTTM record (one scheduled turn).

    Sample-accurate inputs (`start_sample`, `end_sample`, `sample_rate`) are
    converted to 3-decimal seconds at write-time. Same-speaker turns may
    appear as multiple rows; that's expected and matches DIHARD III.
    """

    dialog_id: str
    speaker_id: str
    start_sample: int
    end_sample: int
    sample_rate: int

    def __post_init__(self) -> None:
        if self.sample_rate <= 0:
            raise ValueError(f"sample_rate must be > 0, got {self.sample_rate}")
        if self.end_sample < self.start_sample:
            raise ValueError(
                f"end_sample ({self.end_sample}) must be ≥ start_sample "
                f"({self.start_sample})"
            )
        # Whitespace would corrupt the column-delimited format.
        if any(c.isspace() for c in self.dialog_id):
            raise ValueError(f"dialog_id must not contain whitespace: {self.dialog_id!r}")
        if any(c.isspace() for c in self.speaker_id):
            raise ValueError(f"speaker_id must not contain whitespace: {self.speaker_id!r}")

    @property
    def start_seconds(self) -> float:
        return self.start_sample / self.sample_rate

    @property
    def duration_seconds(self) -> float:
        return (self.end_sample - self.start_sample) / self.sample_rate

    def format_line(self) -> str:
        return (
            f"SPEAKER {self.dialog_id} 1 "
            f"{self.start_seconds:.3f} {self.duration_seconds:.3f} "
            f"<NA> <NA> {self.speaker_id} <NA> <NA>"
        )


def write_rttm(path: Path | str, rows: list[RTTMRow]) -> None:
    """Write RTTM rows to disk, atomically (.partial → rename).

    Rows are emitted in input order (caller should sort by start_sample if
    they want time-ordered output — `pyannote` does this implicitly on
    read, but human readers prefer it).
    """
    p = Path(path)
    if p.suffix != ".rttm":
        raise ValueError(f"write_rttm expects .rttm path, got {p}")
    tmp = p.with_name(p.stem + ".partial.rttm")
    with tmp.open("w") as f:
        for row in rows:
            f.write(row.format_line())
            f.write("\n")
    tmp.replace(p)
