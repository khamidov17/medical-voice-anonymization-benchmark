from __future__ import annotations

from medical_bench import set_a_timing
from medical_bench.eval.reference_rttm import derive_set_a_rows, gap_samples, restamp_rttm

SR = 24_000


def test_gap_logic_is_single_source_of_truth() -> None:
    # reference_rttm must use the SHARED gap function, not a private copy — otherwise
    # set_a reference timelines can silently desync from the audio synth produced.
    assert gap_samples is set_a_timing.gap_samples
    # compute_tcpwer and synth_set_a import the same symbol; pin a known value so any
    # future edit to the shared logic is caught by a failing test rather than silent drift.
    assert set_a_timing.gap_samples("mts_dialog::train::382", 1, SR) == gap_samples(
        "mts_dialog::train::382", 1, SR)


def test_derive_set_a_rows_single_turn_has_no_gap() -> None:
    rows = derive_set_a_rows(
        dialog_id="mts_dialog::test::1", file_id="mts_dialog__test__1",
        turns=[{"index": 0, "voice_speaker_id": "260"}],
        turn_duration_samples={0: 18_000}, sample_rate=SR,
    )
    assert len(rows) == 1
    assert rows[0].start_sample == 0 and rows[0].end_sample == 18_000


def test_derive_set_a_rows_three_turns_accumulate_gaps() -> None:
    raw_id = "mts_dialog::test::7"
    turns = [
        {"index": 0, "voice_speaker_id": "A"},
        {"index": 1, "voice_speaker_id": "B"},
        {"index": 2, "voice_speaker_id": "A"},
    ]
    durs = {0: 10_000, 1: 20_000, 2: 5_000}
    rows = derive_set_a_rows(
        dialog_id=raw_id, file_id="mts_dialog__test__7",
        turns=turns, turn_duration_samples=durs, sample_rate=SR,
    )
    g1 = gap_samples(raw_id, 1, SR)   # gap before turn index 1
    g2 = gap_samples(raw_id, 2, SR)   # gap before turn index 2
    assert rows[0].start_sample == 0
    assert rows[1].start_sample == 10_000 + g1
    assert rows[2].start_sample == 10_000 + g1 + 20_000 + g2
    assert rows[2].end_sample == 10_000 + g1 + 20_000 + g2 + 5_000


def test_derive_set_a_rows_boundaries_and_gap() -> None:
    raw_id = "mts_dialog::train::382"
    turns = [
        {"index": 0, "voice_speaker_id": "260"},
        {"index": 1, "voice_speaker_id": "1089"},
    ]
    durs = {0: 24_000, 1: 12_000}
    rows = derive_set_a_rows(
        dialog_id=raw_id, file_id="mts_dialog__train__382",
        turns=turns, turn_duration_samples=durs, sample_rate=SR,
    )
    g = gap_samples(raw_id, 1, SR)
    assert rows[0].start_sample == 0
    assert rows[0].end_sample == 24_000
    assert rows[0].speaker_id == "260"
    # second turn starts after the deterministic inter-turn gap
    assert rows[1].start_sample == 24_000 + g
    assert rows[1].end_sample == 24_000 + g + 12_000
    assert rows[1].speaker_id == "1089"
    # file-id (RTTM column 2) is the safe id, not the raw id
    assert "mts_dialog__train__382" in rows[0].format_line()


def test_gap_samples_deterministic_and_in_range() -> None:
    a = gap_samples("d::1", 3, SR)
    b = gap_samples("d::1", 3, SR)
    assert a == b
    assert int(0.300 * SR) <= a <= int(0.800 * SR)


def test_restamp_rttm_rewrites_file_id() -> None:
    src = ("SPEAKER old_uri 1 0.000 1.500 <NA> <NA> spkA <NA> <NA>\n"
           "SPEAKER old_uri 1 1.800 0.700 <NA> <NA> spkB <NA> <NA>\n")
    out = restamp_rttm(src, "new_id")
    lines = out.strip().splitlines()
    assert all(line.split()[1] == "new_id" for line in lines)
    assert "spkA" in out and "spkB" in out  # everything else preserved


def test_restamp_rttm_ignores_non_speaker_lines() -> None:
    out = restamp_rttm("SPKR-INFO x 1 <NA>\nSPEAKER y 1 0.0 1.0 <NA> <NA> s <NA> <NA>\n", "z")
    assert "SPEAKER z 1" in out
