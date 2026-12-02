"""Tests for `medical_bench.overlap.rttm`."""

from __future__ import annotations

from pathlib import Path

import pytest

from medical_bench.overlap.rttm import RTTMRow, write_rttm


SR = 24_000


def test_row_format_three_decimal_seconds():
    row = RTTMRow(
        dialog_id="aci_bench::train::D2N001",
        speaker_id="doctor",
        start_sample=80_000,
        end_sample=240_000,
        sample_rate=SR,
    )
    line = row.format_line()
    # start = 80000/24000 = 3.333...; duration = 160000/24000 = 6.667 (rounded to 3dp)
    assert line == (
        "SPEAKER aci_bench::train::D2N001 1 3.333 6.667 <NA> <NA> doctor <NA> <NA>"
    )


def test_row_zero_duration_writes_zero():
    row = RTTMRow(
        dialog_id="d",
        speaker_id="doctor",
        start_sample=1000,
        end_sample=1000,
        sample_rate=SR,
    )
    parts = row.format_line().split()
    assert parts[4] == "0.000"


def test_row_rejects_whitespace_in_speaker():
    with pytest.raises(ValueError, match="speaker_id"):
        RTTMRow(
            dialog_id="d",
            speaker_id="my doctor",
            start_sample=0,
            end_sample=100,
            sample_rate=SR,
        )


def test_row_rejects_negative_sample_rate():
    with pytest.raises(ValueError, match="sample_rate"):
        RTTMRow(
            dialog_id="d",
            speaker_id="doctor",
            start_sample=0,
            end_sample=100,
            sample_rate=0,
        )


def test_row_rejects_end_before_start():
    with pytest.raises(ValueError, match="end_sample"):
        RTTMRow(
            dialog_id="d",
            speaker_id="doctor",
            start_sample=100,
            end_sample=50,
            sample_rate=SR,
        )


def test_write_rttm_writes_one_line_per_row(tmp_path: Path):
    rows = [
        RTTMRow("d", "doctor", 0, 48_000, SR),
        RTTMRow("d", "patient", 48_000, 96_000, SR),
    ]
    p = tmp_path / "out.rttm"
    write_rttm(p, rows)
    assert p.is_file()
    content = p.read_text().splitlines()
    assert len(content) == 2
    assert content[0].startswith("SPEAKER d 1 0.000 2.000")
    assert "patient" in content[1]


def test_write_rttm_atomic_no_partial_left(tmp_path: Path):
    rows = [RTTMRow("d", "doctor", 0, 100, SR)]
    p = tmp_path / "x.rttm"
    write_rttm(p, rows)
    leftover = p.with_name("x.partial.rttm")
    assert not leftover.exists()


def test_write_rttm_rejects_non_rttm_extension(tmp_path: Path):
    rows: list[RTTMRow] = []
    with pytest.raises(ValueError, match=r"\.rttm"):
        write_rttm(tmp_path / "out.txt", rows)


def test_write_rttm_empty_rows_writes_empty_file(tmp_path: Path):
    p = tmp_path / "empty.rttm"
    write_rttm(p, [])
    assert p.is_file()
    assert p.read_text() == ""


def test_optional_pyannote_round_trip(tmp_path: Path):
    """If `pyannote.core` is available, our output must parse cleanly."""
    pa_core = pytest.importorskip("pyannote.core")
    Annotation = pa_core.Annotation  # noqa: N806
    rows = [
        RTTMRow("dlg1", "doctor", 0, 48_000, SR),
        RTTMRow("dlg1", "patient", 40_000, 100_000, SR),
        RTTMRow("dlg1", "doctor", 110_000, 200_000, SR),
    ]
    p = tmp_path / "round_trip.rttm"
    write_rttm(p, rows)
    # pyannote-database is optional; skip if not installed.
    try:
        from pyannote.database.util import load_rttm
    except ImportError:
        pytest.skip("pyannote.database not installed; skipping round-trip parse")
    parsed = load_rttm(str(p))
    assert "dlg1" in parsed
    ann: Annotation = parsed["dlg1"]
    # Three segments back out.
    assert len(list(ann.itersegments())) == 3
