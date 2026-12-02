from __future__ import annotations

import math

from medical_bench.eval.eer import compute_bucket_eer, equal_error_rate
from medical_bench.eval.pairs import EmbeddingRecord


def test_equal_error_rate_synthetic_separated_scores() -> None:
    eer = equal_error_rate([0.95, 0.9, 0.85], [0.2, 0.1, -0.1])
    assert eer == 0.0


def test_compute_eer_small_two_dialog_fixture() -> None:
    records = [
        EmbeddingRecord("d1", "voice_a", "test", "set_b", "overlap_00", "clean", "original", "doctor", "lt5", [1.0, 0.0]),
        EmbeddingRecord("d2", "voice_a", "test", "set_b", "overlap_00", "clean", "original", "doctor", "lt5", [0.9, 0.1]),
        EmbeddingRecord("d3", "voice_b", "test", "set_b", "overlap_00", "clean", "original", "doctor", "lt5", [0.0, 1.0]),
        EmbeddingRecord("d4", "voice_c", "test", "set_b", "overlap_00", "clean", "original", "doctor", "lt5", [-1.0, 0.0]),
    ]

    result = compute_bucket_eer(records, seed=0, n_positive=10, n_negative=10)

    assert result["n_positive"] == 1
    assert result["n_negative"] > 0
    assert math.isfinite(result["eer"])
    assert result["eer"] == 0.0