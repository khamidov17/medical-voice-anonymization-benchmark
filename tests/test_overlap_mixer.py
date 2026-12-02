"""Tests for `medical_bench.overlap.mixer`."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from medical_bench.overlap.mixer import (
    PEAK_DBFS_CEILING,
    TARGET_LUFS,
    deterministic_peak_scale,
    lufs_normalize,
    measure_integrated_lufs,
    read_turn_wav,
    render_mix,
    write_wav_atomic,
)


SR = 24_000


def _sine(seconds: float, freq: float = 440.0, amp: float = 0.5, sr: int = SR) -> np.ndarray:
    """Generate a single-channel float32 sine for fixtures."""
    n = int(seconds * sr)
    t = np.arange(n, dtype=np.float32) / sr
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)


# --- read_turn_wav -------------------------------------------------------


def test_read_turn_wav_mono(tmp_path: Path):
    audio = _sine(1.0)
    p = tmp_path / "mono.wav"
    sf.write(str(p), audio, SR, subtype="PCM_16")
    out = read_turn_wav(p, expected_sample_rate=SR)
    assert out.ndim == 1
    assert out.dtype == np.float32
    assert out.shape[0] == SR


def test_read_turn_wav_rate_mismatch_raises(tmp_path: Path):
    audio = _sine(1.0, sr=16_000)
    p = tmp_path / "wrong_sr.wav"
    sf.write(str(p), audio, 16_000, subtype="PCM_16")
    with pytest.raises(ValueError, match="sample-rate mismatch"):
        read_turn_wav(p, expected_sample_rate=SR)


def test_read_turn_wav_stereo_rejected(tmp_path: Path):
    audio = np.stack([_sine(0.5), _sine(0.5, freq=880.0)], axis=1)
    p = tmp_path / "stereo.wav"
    sf.write(str(p), audio, SR, subtype="PCM_16")
    with pytest.raises(ValueError, match="multi-channel"):
        read_turn_wav(p, expected_sample_rate=SR)


# --- lufs_normalize ------------------------------------------------------


def test_lufs_normalize_brings_to_target():
    # A clear sine at 0.5 amp is well above -23 LUFS — normalize should attenuate.
    audio = _sine(1.0, amp=0.5)
    out, outcome = lufs_normalize(audio, SR)
    assert outcome.applied
    # Re-measure normalized loudness
    final = measure_integrated_lufs(out, SR)
    assert abs(final - TARGET_LUFS) < 0.5, f"final {final} not close to {TARGET_LUFS}"


def test_lufs_normalize_silent_passthrough():
    audio = np.zeros(SR, dtype=np.float32)
    out, outcome = lufs_normalize(audio, SR)
    assert not outcome.applied
    assert math.isinf(outcome.measured_lufs) or math.isnan(outcome.measured_lufs) or outcome.measured_lufs == float("-inf")
    np.testing.assert_array_equal(out, audio)


def test_lufs_normalize_empty_input():
    audio = np.zeros(0, dtype=np.float32)
    out, outcome = lufs_normalize(audio, SR)
    assert not outcome.applied
    assert out.shape[0] == 0


def test_lufs_normalize_rejects_non_mono():
    audio = np.zeros((SR, 2), dtype=np.float32)
    with pytest.raises(ValueError, match="1-D"):
        lufs_normalize(audio, SR)


def test_lufs_normalize_short_clip_skipped():
    # 300 ms < 400 ms BS.1770 gating window → applied=False, audio unchanged.
    audio = _sine(0.3, amp=0.5)
    out, outcome = lufs_normalize(audio, SR)
    assert not outcome.applied
    np.testing.assert_array_equal(out, audio)


# --- render_mix ----------------------------------------------------------


def test_render_mix_sample_accurate_placement():
    a = np.ones(100, dtype=np.float32) * 0.1
    b = np.ones(100, dtype=np.float32) * 0.2
    out = render_mix(
        [(0, 100, a), (50, 150, b)],
        total_samples=150,
    )
    # 0–50: only a → 0.1
    # 50–100: a+b → 0.3
    # 100–150: only b → 0.2
    np.testing.assert_allclose(out[:50], 0.1, atol=1e-7)
    np.testing.assert_allclose(out[50:100], 0.3, atol=1e-7)
    np.testing.assert_allclose(out[100:150], 0.2, atol=1e-7)


def test_render_mix_no_off_by_one_at_boundaries():
    a = np.array([0.1, 0.2, 0.3], dtype=np.float32)
    b = np.array([0.5, 0.5], dtype=np.float32)
    # b starts exactly where a ends → no overlap sample.
    out = render_mix([(0, 3, a), (3, 5, b)], total_samples=5)
    np.testing.assert_array_equal(out, np.array([0.1, 0.2, 0.3, 0.5, 0.5], dtype=np.float32))


def test_render_mix_three_way_sums():
    a = np.full(100, 0.1, dtype=np.float32)
    b = np.full(100, 0.2, dtype=np.float32)
    c = np.full(100, 0.3, dtype=np.float32)
    # All overlap [40, 60)
    out = render_mix(
        [(0, 100, a), (20, 120, b), (40, 140, c)],
        total_samples=140,
    )
    np.testing.assert_allclose(out[40:60], 0.6, atol=1e-6)


def test_render_mix_length_mismatch_raises():
    a = np.ones(50, dtype=np.float32)
    with pytest.raises(ValueError, match="requires"):
        render_mix([(0, 100, a)], total_samples=100)


def test_render_mix_out_of_bounds_raises():
    a = np.ones(50, dtype=np.float32)
    with pytest.raises(ValueError, match="out of bounds"):
        render_mix([(80, 130, a)], total_samples=100)


def test_render_mix_negative_total_rejected():
    with pytest.raises(ValueError):
        render_mix([], total_samples=-1)


def test_render_mix_empty_placements_returns_zeros():
    out = render_mix([], total_samples=1000)
    assert out.shape == (1000,)
    assert np.all(out == 0.0)


# --- deterministic_peak_scale -------------------------------------------


def test_peak_scale_no_op_below_ceiling():
    audio = np.full(1000, 0.5, dtype=np.float32)  # well below -1 dBFS
    out, scale = deterministic_peak_scale(audio)
    assert scale == 1.0
    np.testing.assert_array_equal(out, audio)


def test_peak_scale_attenuates_above_ceiling():
    audio = np.full(1000, 1.5, dtype=np.float32)  # peak > 0 dBFS
    out, scale = deterministic_peak_scale(audio)
    assert scale < 1.0
    peak = float(np.max(np.abs(out)))
    ceiling_linear = 10 ** (PEAK_DBFS_CEILING / 20.0)
    assert peak == pytest.approx(ceiling_linear, abs=1e-6)


def test_peak_scale_deterministic_same_input_same_scale():
    audio = np.linspace(-1.5, 1.5, 1000, dtype=np.float32)
    _, s1 = deterministic_peak_scale(audio.copy())
    _, s2 = deterministic_peak_scale(audio.copy())
    assert s1 == s2


def test_peak_scale_empty_input():
    audio = np.zeros(0, dtype=np.float32)
    out, scale = deterministic_peak_scale(audio)
    assert scale == 1.0
    assert out.shape[0] == 0


# --- measure_integrated_lufs --------------------------------------------


def test_measure_lufs_returns_finite_for_speech_like():
    audio = _sine(2.0, amp=0.3)  # 2s sine, well-above noise floor
    lufs = measure_integrated_lufs(audio, SR)
    assert math.isfinite(lufs)


def test_measure_lufs_silent_returns_neg_inf():
    audio = np.zeros(SR, dtype=np.float32)
    lufs = measure_integrated_lufs(audio, SR)
    assert lufs == float("-inf") or not math.isfinite(lufs)


def test_measure_lufs_empty_returns_neg_inf():
    audio = np.zeros(0, dtype=np.float32)
    lufs = measure_integrated_lufs(audio, SR)
    assert lufs == float("-inf")


def test_measure_lufs_short_mix_returns_neg_inf_not_crash():
    # previously `pyloudnorm.Meter.integrated_loudness`
    # raised ValueError on inputs < 400 ms BS.1770 gate. Guard added so
    # final mix shorter than the gate returns -inf instead of crashing.
    audio = np.full(int(0.3 * SR), 0.1, dtype=np.float32)  # 300 ms
    lufs = measure_integrated_lufs(audio, SR)
    assert lufs == float("-inf")


# --- write_wav_atomic ----------------------------------------------------


def test_write_wav_atomic_round_trip(tmp_path: Path):
    audio = _sine(0.5, amp=0.2)
    target = tmp_path / "out.wav"
    write_wav_atomic(target, audio, SR)
    assert target.is_file()
    back, sr = sf.read(str(target), dtype="float32")
    assert sr == SR
    # PCM_16 quantization tolerance
    np.testing.assert_allclose(back, audio, atol=1.5e-4)


def test_write_wav_atomic_no_partial_left_behind(tmp_path: Path):
    audio = _sine(0.1)
    target = tmp_path / "x.wav"
    write_wav_atomic(target, audio, SR)
    leftover = target.with_name("x.partial.wav")
    assert not leftover.exists()


def test_write_wav_atomic_rejects_non_wav_extension(tmp_path: Path):
    audio = _sine(0.1)
    with pytest.raises(ValueError, match=r"\.wav"):
        write_wav_atomic(tmp_path / "out.flac", audio, SR)
