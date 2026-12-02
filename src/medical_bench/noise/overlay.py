"""RMS-SNR ambient-noise overlay for Phase 6 Set D."""

from __future__ import annotations

import hashlib
import math
from typing import Any

import numpy as np

from medical_bench.overlap.mixer import (
    PEAK_DBFS_CEILING,
    deterministic_peak_scale,
    measure_integrated_lufs,
)

SAMPLE_RATE = 24000
SNR_LEVELS_DB = (20, 15, 10)
CODE_REVISION = "phase6-rev2"


def _rms(audio: np.ndarray) -> float:
    if audio.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(audio.astype(np.float64)))))


def _dbfs(value: float) -> float:
    if value <= 0.0:
        return float("-inf")
    return 20.0 * math.log10(value)


def _seed_to_offset(seed_str: str | None, n: int) -> int:
    if n <= 0:
        return 0
    if seed_str is None:
        return 0
    seed = int(hashlib.md5(seed_str.encode()).hexdigest(), 16)
    return seed % n


def tile_or_trim_noise(
    noise: np.ndarray,
    target_len: int,
    *,
    offset_samples: int = 0,
) -> tuple[np.ndarray, int, int]:
    if noise.ndim != 1:
        raise ValueError(f"noise must be mono 1-D, got shape {noise.shape}")
    if noise.size == 0:
        raise ValueError("noise must not be empty")
    if target_len < 0:
        raise ValueError(f"target_len must be >= 0, got {target_len}")
    offset = int(offset_samples) % noise.size
    if target_len == 0:
        return np.zeros(0, dtype=np.float32), offset, 0
    idx = (np.arange(target_len, dtype=np.int64) + offset) % noise.size
    tiled = noise[idx].astype(np.float32, copy=False)
    n_loops = math.ceil((offset + target_len) / noise.size)
    return tiled, offset, int(n_loops)


def snr_mix(
    speech: np.ndarray,
    noise: np.ndarray,
    target_snr_db: float,
    *,
    peak_dbfs_ceiling: float = PEAK_DBFS_CEILING,
    sample_rate: int = SAMPLE_RATE,
    noise_offset_seed: str | None = None,
    noise_offset_samples: int | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Return speech+noise at a target file-level RMS component SNR."""
    speech = np.asarray(speech, dtype=np.float32)
    noise = np.asarray(noise, dtype=np.float32)
    if speech.ndim != 1:
        raise ValueError(f"speech must be mono 1-D, got shape {speech.shape}")
    if noise.ndim != 1:
        raise ValueError(f"noise must be mono 1-D, got shape {noise.shape}")

    speech_lufs = measure_integrated_lufs(speech, sample_rate)
    if not math.isfinite(speech_lufs):
        raise ValueError("silent or too-short speech cannot host SNR")
    speech_rms = _rms(speech)
    if speech_rms <= 0.0:
        raise ValueError("zero-RMS speech cannot host SNR")

    offset = (
        int(noise_offset_samples)
        if noise_offset_samples is not None
        else _seed_to_offset(noise_offset_seed, noise.size)
    )
    noise_tiled, offset, n_loops = tile_or_trim_noise(
        noise, speech.shape[0], offset_samples=offset
    )
    noise_rms = _rms(noise_tiled)
    if noise_rms <= 0.0:
        raise ValueError("zero-RMS noise cannot be mixed")

    target_noise_rms = speech_rms * 10 ** (-float(target_snr_db) / 20.0)
    gain = target_noise_rms / noise_rms
    noise_scaled = noise_tiled * gain
    mix = speech + noise_scaled

    scaled, scale = deterministic_peak_scale(mix, ceiling_dbfs=peak_dbfs_ceiling)
    peak = float(np.max(np.abs(scaled))) if scaled.size else 0.0
    component_snr = 20.0 * math.log10(speech_rms / (gain * noise_rms))

    meta: dict[str, Any] = {
        "noise_target_snr_db": float(target_snr_db),
        "noise_component_snr_db": float(component_snr),
        "noise_loop_offset_s": float(offset / sample_rate),
        "noise_n_loops": int(n_loops),
        "speech_rms_dbfs": float(_dbfs(speech_rms)),
        "speech_lufs": float(speech_lufs),
        "post_mix_lufs": float(measure_integrated_lufs(scaled, sample_rate)),
        "post_mix_peak_dbfs": float(_dbfs(peak)),
        "post_mix_peak_scale_applied": float(scale),
    }
    return scaled.astype(np.float32, copy=False), meta
