from __future__ import annotations

import numpy as np

from medical_bench.anon.diarize import Segment
from medical_bench.anon.ref_centroid import pick_centroid_ref

SR = 24_000


def _sine(seconds: float, amp: float) -> np.ndarray:
    t = np.arange(int(seconds * SR), dtype=np.float32) / SR
    return (amp * np.sin(2 * np.pi * 440.0 * t)).astype(np.float32)


def _rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x.astype(np.float64)))))


def test_pick_centroid_ref_highest_rms_5s_slice() -> None:
    audio = np.concatenate(
        [
            np.zeros(10 * SR, dtype=np.float32),
            _sine(5.0, 0.03),
            _sine(5.0, 0.2),
            np.zeros(10 * SR, dtype=np.float32),
        ]
    )
    ref = pick_centroid_ref(audio, [Segment(0.0, 30.0, "S0")], "S0", sample_rate=SR)
    assert ref.shape == (5 * SR,)
    assert _rms(ref) > 0.10


def test_pick_centroid_ref_falls_back_to_short_cluster() -> None:
    audio = _sine(2.0, 0.2)
    ref = pick_centroid_ref(audio, [Segment(0.0, 2.0, "S0")], "S0", sample_rate=SR)
    assert ref.shape == audio.shape


def test_pick_centroid_ref_is_deterministic() -> None:
    audio = np.concatenate([_sine(5.0, 0.1), _sine(5.0, 0.2)])
    segs = [Segment(0.0, 10.0, "S0")]
    a = pick_centroid_ref(audio, segs, "S0", sample_rate=SR)
    b = pick_centroid_ref(audio, segs, "S0", sample_rate=SR)
    np.testing.assert_array_equal(a, b)
