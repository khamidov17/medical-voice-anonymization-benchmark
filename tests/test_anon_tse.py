from __future__ import annotations

import numpy as np
import pytest

from medical_bench.anon.tse import SAMPLE_RATE, WeSepTSE, is_silent, normalize_tse_output


def _sine(freq: float = 440.0, seconds: float = 1.0, amp: float = 0.1) -> np.ndarray:
    t = np.arange(int(seconds * SAMPLE_RATE), dtype=np.float32) / SAMPLE_RATE
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)


class FakeModel:
    def __init__(self):
        self.calls = []

    def extract(self, mix, ref, sr):
        self.calls.append((len(mix), len(ref), sr))
        return mix * 0.5


def test_tse_call_shape_and_dtype() -> None:
    model = FakeModel()
    tse = WeSepTSE(model=model)
    mix = _sine(seconds=2.0)
    ref = _sine(freq=660.0)
    out = tse.extract(mix, ref, sample_rate=SAMPLE_RATE)
    assert model.calls == [(len(mix), len(ref), SAMPLE_RATE)]
    assert out.shape == mix.shape
    assert out.dtype == np.float32


def test_normalize_tse_output_pads_and_trims() -> None:
    short = normalize_tse_output(np.ones(10, dtype=np.float32), 12)
    assert short.shape == (12,)
    assert short[-1] == 0.0
    long = normalize_tse_output(np.ones(20, dtype=np.float32), 12)
    assert long.shape == (12,)


def test_silent_mixture_raises() -> None:
    tse = WeSepTSE(model=FakeModel())
    with pytest.raises(ValueError, match="mixture"):
        tse.extract(np.zeros(SAMPLE_RATE, dtype=np.float32), _sine())


def test_silent_ref_raises() -> None:
    tse = WeSepTSE(model=FakeModel())
    with pytest.raises(ValueError, match="reference"):
        tse.extract(_sine(), np.zeros(SAMPLE_RATE, dtype=np.float32))


def test_is_silent_threshold() -> None:
    assert is_silent(np.zeros(1000, dtype=np.float32))
    assert not is_silent(_sine(amp=0.1))
