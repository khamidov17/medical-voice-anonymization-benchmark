"""Unit tests for compute_tcpwer helpers (no NeMo, no meeteval)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "src"))

# We import functions that don't require nemo/meeteval at module load time.
# compute_tcpwer imports those at runtime inside _run_meeteval / ParakeetASR.
from compute_tcpwer import (  # noqa: E402
    build_hyp_from_words_and_diar,
    build_ref_set_a,
    build_ref_set_c,
)


def test_build_ref_set_a_respects_gap_samples(tmp_path: Path) -> None:
    """Reference timing must include the deterministic silence gaps."""
    dialog_id = "mts_dialog::test::42"
    sr = 24000
    manifest = {
        "turns": [
            {"speaker_id": "doctor", "duration_s": 1.0},
            {"speaker_id": "patient", "duration_s": 2.0},
            {"speaker_id": "doctor", "duration_s": 0.5},
        ]
    }
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest))
    upstream_turns = [
        {"text": "Hello, how are you?"},
        {"text": "I feel fine, doctor."},
        {"text": "Good to hear."},
    ]
    segs = build_ref_set_a(
        dialog_id=dialog_id, manifest_path=manifest_path,
        upstream_turns=upstream_turns, sample_rate=sr,
    )
    assert len(segs) == 3, "one ref segment per non-empty turn"
    # turn 0 starts at 0
    assert segs[0]["start_time"] == 0.0
    # turn 1 starts AFTER turn 0 ends + a gap (not adjacent)
    assert segs[1]["start_time"] > segs[0]["end_time"], "must include silence gap"
    # turn 2 same
    assert segs[2]["start_time"] > segs[1]["end_time"]
    # text is normalized (lowercased + punctuation stripped)
    assert segs[0]["words"] == "hello how are you"
    assert segs[1]["words"] == "i feel fine doctor"
    # speaker ids preserved
    assert [s["speaker"] for s in segs] == ["doctor", "patient", "doctor"]


def test_build_ref_set_c_uses_timing_turns(tmp_path: Path) -> None:
    timing = {
        "target_overlap_ratio": 0.0,
        "actual_overlap_ratio": 0.0,
        "overlapped_speech_samples": 0,
        "sample_rate": 24000,
        "turns": [
            {"index": 0, "speaker_id": "doctor", "start_sample": 0, "end_sample": 48000},
            {"index": 1, "speaker_id": "patient", "start_sample": 60000, "end_sample": 96000},
        ],
    }
    path = tmp_path / "timing.json"
    path.write_text(json.dumps(timing))
    upstream_turns = [{"text": "Hello!"}, {"text": "Hi back."}]
    segs = build_ref_set_c(
        dialog_id="d", timing_path=path, upstream_turns=upstream_turns
    )
    assert len(segs) == 2
    assert segs[0]["start_time"] == 0.0
    assert segs[0]["end_time"] == 48000 / 24000.0
    assert segs[1]["start_time"] == 60000 / 24000.0
    assert segs[0]["words"] == "hello"
    assert segs[0]["speaker"] == "doctor"


def test_build_ref_set_c_rejects_overlapping_data(tmp_path: Path) -> None:
    """Must abort if actual_overlap_ratio > 0 (overlap_00 guard)."""
    import pytest
    timing = {
        "target_overlap_ratio": 0.0,
        "actual_overlap_ratio": 0.05,
        "overlapped_speech_samples": 1234,
        "sample_rate": 24000,
        "turns": [{"index": 0, "speaker_id": "d", "start_sample": 0, "end_sample": 48000}],
    }
    path = tmp_path / "timing.json"
    path.write_text(json.dumps(timing))
    with pytest.raises(ValueError, match="overlap_00"):
        build_ref_set_c(dialog_id="d", timing_path=path, upstream_turns=[{"text": "x"}])


def test_bucket_words_by_diar_uses_midpoint() -> None:
    """A word's midpoint decides its segment (handles boundary words)."""
    diar = [
        {"start_s": 0.0, "end_s": 2.0, "label": "doctor"},
        {"start_s": 2.0, "end_s": 5.0, "label": "patient"},
    ]
    words = [
        ("hello", 0.1, 0.5),       # mid 0.30 → doctor
        ("how", 0.6, 1.0),         # mid 0.80 → doctor
        ("are", 1.9, 2.3),         # mid 2.10 → patient (spans the boundary)
        ("you", 2.5, 2.9),         # mid 2.70 → patient
        ("Doctor!", 3.0, 3.3),     # mid 3.15 → patient; normalize → "doctor"
        ("", 4.0, 4.1),            # empty after normalization → dropped (not counted)
    ]
    hyp, n_dropped = build_hyp_from_words_and_diar(dialog_id="d", words=words, diar_segments=diar)
    assert len(hyp) == 2
    assert hyp[0]["speaker"] == "doctor"
    assert hyp[0]["words"] == "hello how"
    assert hyp[1]["speaker"] == "patient"
    assert hyp[1]["words"] == "are you doctor"
    assert n_dropped == 0  # all non-empty words landed in some segment


def test_bucket_drops_words_outside_any_segment() -> None:
    diar = [{"start_s": 1.0, "end_s": 2.0, "label": "x"}]
    words = [("early", 0.0, 0.4), ("inside", 1.2, 1.5), ("late", 3.0, 3.4)]
    hyp, n_dropped = build_hyp_from_words_and_diar(dialog_id="d", words=words, diar_segments=diar)
    assert len(hyp) == 1
    assert hyp[0]["words"] == "inside"
    assert n_dropped == 2  # "early" and "late" are outside the only segment


def test_count_diar_overlap_detects_predicted_self_overlap() -> None:
    from compute_tcpwer import _count_diar_overlap
    # no overlap
    assert _count_diar_overlap([
        {"start_s": 0.0, "end_s": 1.0}, {"start_s": 1.0, "end_s": 2.0}
    ]) == 0
    # one overlapping pair (segment 2 starts before segment 1 ends)
    assert _count_diar_overlap([
        {"start_s": 0.0, "end_s": 1.5}, {"start_s": 1.0, "end_s": 2.0}
    ]) == 1


def test_build_ref_set_a_empty_manifest_returns_empty(tmp_path: Path) -> None:
    path = tmp_path / "no.json"  # doesn't exist
    assert build_ref_set_a(
        dialog_id="d", manifest_path=path, upstream_turns=[], sample_rate=24000
    ) == []
