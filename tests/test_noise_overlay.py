from __future__ import annotations

import math

import numpy as np
import pytest

import medical_bench.noise.overlay as overlay
from medical_bench.noise.overlay import snr_mix, tile_or_trim_noise

SR = 24000


def _sine(freq: float = 440.0, seconds: float = 1.0, amp: float = 0.1) -> np.ndarray:
    t = np.arange(int(SR * seconds), dtype=np.float32) / SR
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def _rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x.astype(np.float64)))))


def test_snr_mix_produces_target_component_snr() -> None:
    speech = _sine(amp=0.08)
    noise = _sine(freq=1000, amp=0.03)
    _mix, meta = snr_mix(speech, noise, 15)
    assert meta["noise_component_snr_db"] == pytest.approx(15.0, abs=0.01)


def test_mix_is_deterministic_for_same_inputs() -> None:
    speech = _sine()
    noise = _sine(freq=1200, amp=0.02)
    a, ma = snr_mix(speech, noise, 10, noise_offset_seed="x")
    b, mb = snr_mix(speech, noise, 10, noise_offset_seed="x")
    np.testing.assert_array_equal(a, b)
    assert ma == mb


def test_short_noise_is_looped_to_cover_speech() -> None:
    speech = _sine(seconds=1.0)
    noise = _sine(seconds=0.25, freq=800, amp=0.02)
    mix, meta = snr_mix(speech, noise, 20, noise_offset_samples=0)
    assert len(mix) == len(speech)
    assert meta["noise_n_loops"] == 4


def test_long_noise_is_trimmed_to_speech_length() -> None:
    speech = _sine(seconds=1.0)
    noise = _sine(seconds=2.0, freq=800, amp=0.02)
    tiled, _offset, loops = tile_or_trim_noise(noise, len(speech), offset_samples=0)
    assert len(tiled) == len(speech)
    assert loops == 1


def test_silent_speech_raises_value_error() -> None:
    with pytest.raises(ValueError, match="speech"):
        snr_mix(np.zeros(SR, dtype=np.float32), _sine(amp=0.02), 15)


def test_zero_rms_noise_raises_value_error() -> None:
    with pytest.raises(ValueError, match="noise"):
        snr_mix(_sine(), np.zeros(SR, dtype=np.float32), 15)


def test_peak_scale_triggers_above_minus_1_dbfs() -> None:
    speech = _sine(amp=0.95)
    noise = _sine(freq=1000, amp=0.9)
    mix, meta = snr_mix(speech, noise, 0)
    assert meta["post_mix_peak_scale_applied"] < 1.0
    assert np.max(np.abs(mix)) <= 10 ** (-1 / 20) + 1e-6


def test_peak_scale_preserves_component_snr() -> None:
    speech = _sine(amp=0.95)
    noise = _sine(freq=1000, amp=0.9)
    _mix, meta = snr_mix(speech, noise, 0)
    assert meta["post_mix_peak_scale_applied"] < 1.0
    assert meta["noise_component_snr_db"] == pytest.approx(0.0, abs=0.01)


def test_lufs_measurement_reuses_400ms_guard() -> None:
    short = _sine(seconds=0.1)
    with pytest.raises(ValueError, match="speech"):
        snr_mix(short, _sine(seconds=1.0, amp=0.02), 15)


def test_snr_mix_calls_shared_lufs_measurement(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []

    def fake_measure(audio: np.ndarray, sample_rate: int) -> float:
        calls.append((len(audio), sample_rate))
        return -23.0

    monkeypatch.setattr(overlay, "measure_integrated_lufs", fake_measure)
    snr_mix(_sine(), _sine(freq=900, amp=0.02), 15)
    assert len(calls) == 2
    assert all(sr == SR for _n, sr in calls)


def test_timing_schema_fields_present() -> None:
    _mix, meta = snr_mix(_sine(), _sine(freq=700, amp=0.02), 15)
    required = {
        "noise_target_snr_db",
        "noise_component_snr_db",
        "noise_loop_offset_s",
        "noise_n_loops",
        "speech_rms_dbfs",
        "speech_lufs",
        "post_mix_lufs",
        "post_mix_peak_dbfs",
        "post_mix_peak_scale_applied",
    }
    assert required.issubset(meta)
    assert all(k in meta for k in required)
    assert math.isfinite(meta["post_mix_peak_dbfs"])
