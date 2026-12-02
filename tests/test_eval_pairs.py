from __future__ import annotations

from medical_bench.eval.pairs import EmbeddingRecord, sample_eer_pairs


def _rec(dialog: str, voice: str, role: str, duration_bin: str) -> EmbeddingRecord:
    return EmbeddingRecord(
        dialog_id=dialog,
        voice_speaker_id=voice,
        split="test",
        source_set="set_c",
        overlap="overlap_05",
        snr="clean",
        variant="original",
        role=role,
        duration_bin=duration_bin,
        embedding=[1.0, 0.0],
    )


def test_stratified_pair_sampler_is_deterministic_and_balanced() -> None:
    records = [
        _rec("d1", "v1", "doctor", "lt5"),
        _rec("d2", "v1", "doctor", "lt5"),
        _rec("d3", "v2", "doctor", "lt5"),
        _rec("d4", "v3", "doctor", "lt5"),
        _rec("d5", "v4", "patient", "15_30"),
        _rec("d6", "v4", "patient", "15_30"),
        _rec("d7", "v5", "patient", "15_30"),
        _rec("d8", "v6", "patient", "15_30"),
    ]

    pos1, neg1 = sample_eer_pairs(records, n_positive=10, n_negative=10, seed=7)
    pos2, neg2 = sample_eer_pairs(records, n_positive=10, n_negative=10, seed=7)

    assert pos1 == pos2
    assert neg1 == neg2
    assert {p[0].role for p in pos1} == {"doctor", "patient"}
    assert {p[0].role for p in neg1} == {"doctor", "patient"}
    assert all(a.voice_speaker_id == b.voice_speaker_id for a, b in pos1)
    assert all(a.voice_speaker_id != b.voice_speaker_id for a, b in neg1)

