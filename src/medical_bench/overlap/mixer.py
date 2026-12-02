"""Audio I/O + mix rendering for Set B.

Three concerns, kept narrow so the scheduler can be tested without numpy
audio in the loop:

  * `lufs_normalize` — per-turn loudness normalization to -23 LUFS
    (plan §5). Silent / -inf turns pass through unchanged with a log
    message.

  * `render_mix` — sample-accurate placement of pre-normalized turns onto
    a mono float32 buffer, followed by deterministic linear peak scaling
    if the mix exceeds -1 dBFS (plan §4 Step 8 / §5 point 4).

  * `read_turn_wav` — single-channel WAV reader that enforces the
    expected sample rate at the boundary so a mismatched input fails
    BEFORE any write side-effect (plan §11 failure mode #6).

Determinism: `render_mix` does turn-by-turn `output[start:end] += audio`
which is order-stable; peak scaling uses a single float scalar, no
SIMD reduction order issues at this granularity.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyloudnorm as pyln
import soundfile as sf

logger = logging.getLogger(__name__)


TARGET_LUFS = -23.0
PEAK_DBFS_CEILING = -1.0  # final peak target if scaling triggers
# BS.1770 integrated loudness uses a 400 ms gating block; anything shorter
# than this can't be measured reliably (pyloudnorm raises or returns NaN).
# We skip normalization for these clips — the per-turn LUFS audit just
# records `applied=False` so downstream can see we deliberately bypassed.
MIN_LUFS_DURATION_MS = 400


@dataclass(frozen=True)
class NormalizationOutcome:
    """Per-turn loudness audit (recorded in `timing.json` only if needed)."""

    measured_lufs: float
    target_lufs: float
    applied: bool  # False if we skipped (e.g., silent turn)


def read_turn_wav(path: Path | str, *, expected_sample_rate: int) -> np.ndarray:
    """Load a mono float32 turn from disk.

    Raises `ValueError` if the WAV's sample rate doesn't match
    `expected_sample_rate` or if the file is multi-channel (caller has
    already chosen the target SR for the whole dialog).
    """
    p = Path(path)
    audio, sr = sf.read(str(p), dtype="float32", always_2d=False)
    if sr != expected_sample_rate:
        raise ValueError(
            f"sample-rate mismatch reading {p}: expected {expected_sample_rate}, got {sr}"
        )
    if audio.ndim == 2:
        if audio.shape[1] == 1:
            audio = audio[:, 0]
        else:
            raise ValueError(
                f"multi-channel input not supported ({audio.shape[1]} channels) at {p}"
            )
    return audio.astype(np.float32, copy=False)


def lufs_normalize(
    audio: np.ndarray,
    sample_rate: int,
    *,
    target_lufs: float = TARGET_LUFS,
) -> tuple[np.ndarray, NormalizationOutcome]:
    """Normalize a mono float32 buffer to `target_lufs` (BS.1770).

    Silent / -inf integrated-loudness turns pass through unchanged and are
    flagged via `NormalizationOutcome.applied=False`. Mono only.
    """
    if audio.ndim != 1:
        raise ValueError(f"lufs_normalize expects 1-D audio, got shape {audio.shape}")
    if audio.size == 0:
        return audio, NormalizationOutcome(
            measured_lufs=float("-inf"), target_lufs=target_lufs, applied=False
        )

    min_samples = int(MIN_LUFS_DURATION_MS / 1000.0 * sample_rate)
    if audio.shape[0] < min_samples:
        # Too short for BS.1770 gating; skip but keep the buffer intact so
        # the rendered turn still has its original speech loudness.
        logger.info(
            "lufs_normalize: input shorter than %d ms (%d samples < %d), skipping",
            MIN_LUFS_DURATION_MS,
            audio.shape[0],
            min_samples,
        )
        return audio, NormalizationOutcome(
            measured_lufs=float("-inf"), target_lufs=target_lufs, applied=False
        )

    meter = pyln.Meter(sample_rate)
    try:
        measured = float(meter.integrated_loudness(audio))
    except (ValueError, RuntimeError) as e:
        # Defense in depth: pyloudnorm sometimes raises on edge inputs that
        # passed the duration gate (e.g., DC-only). We never want one bad
        # turn to break the whole dialog render.
        logger.warning(
            "lufs_normalize: pyloudnorm raised %s, skipping normalization",
            type(e).__name__,
        )
        return audio, NormalizationOutcome(
            measured_lufs=float("-inf"), target_lufs=target_lufs, applied=False
        )
    if not math.isfinite(measured):
        logger.info(
            "lufs_normalize: integrated_loudness=%s (silent/empty input), skipping",
            measured,
        )
        return audio, NormalizationOutcome(
            measured_lufs=measured, target_lufs=target_lufs, applied=False
        )

    gain_db = target_lufs - measured
    scale = 10 ** (gain_db / 20.0)
    out = (audio * scale).astype(np.float32, copy=False)
    return out, NormalizationOutcome(
        measured_lufs=measured, target_lufs=target_lufs, applied=True
    )


def render_mix(
    placements: list[tuple[int, int, np.ndarray]],
    *,
    total_samples: int,
) -> np.ndarray:
    """Sum pre-normalized turns into a mono float32 buffer.

    `placements` is a list of (start_sample, end_sample, audio) tuples. The
    audio length must equal `end_sample - start_sample` (the scheduler is
    sample-accurate by design — caller should not pad here). Mismatches
    raise `ValueError` so a silent bug doesn't bury an off-by-one.
    """
    if total_samples < 0:
        raise ValueError(f"total_samples must be ≥ 0, got {total_samples}")
    out = np.zeros(total_samples, dtype=np.float32)
    for start, end, audio in placements:
        if start < 0 or end > total_samples or end < start:
            raise ValueError(
                f"placement [{start}, {end}) out of bounds for buffer length {total_samples}"
            )
        expected_len = end - start
        if audio.shape[0] != expected_len:
            raise ValueError(
                f"placement at [{start}, {end}) requires {expected_len} samples, "
                f"got {audio.shape[0]} (caller must trim/pad before render_mix)"
            )
        if audio.ndim != 1:
            raise ValueError(f"render_mix expects 1-D audio, got shape {audio.shape}")
        out[start:end] += audio.astype(np.float32, copy=False)
    return out


def deterministic_peak_scale(
    audio: np.ndarray,
    *,
    ceiling_dbfs: float = PEAK_DBFS_CEILING,
) -> tuple[np.ndarray, float]:
    """Linear-scale to keep peak below `ceiling_dbfs`. Plan §4 Step 8.

    Returns (`scaled_audio`, `applied_scale`). `applied_scale == 1.0` means
    no scaling was needed. NOT a dynamic limiter — same input
    always produces same output.
    """
    if audio.size == 0:
        return audio, 1.0
    peak = float(np.max(np.abs(audio)))
    ceiling_linear = 10 ** (ceiling_dbfs / 20.0)
    if peak <= ceiling_linear:
        return audio, 1.0
    scale = ceiling_linear / peak
    return (audio * scale).astype(np.float32, copy=False), scale


def measure_integrated_lufs(audio: np.ndarray, sample_rate: int) -> float:
    """Final-mix LUFS measurement (plan §5 point 2 / §4 Step 9).

    Returns `-inf` for silent / too-short input rather than raising — the
    value is recorded in `timing.json` for audit, never gated on. Mirrors
    the guards in `lufs_normalize`.
    """
    if audio.size == 0:
        return float("-inf")
    min_samples = int(MIN_LUFS_DURATION_MS / 1000.0 * sample_rate)
    if audio.shape[0] < min_samples:
        logger.info(
            "measure_integrated_lufs: input shorter than %d ms (%d < %d), returning -inf",
            MIN_LUFS_DURATION_MS,
            audio.shape[0],
            min_samples,
        )
        return float("-inf")
    meter = pyln.Meter(sample_rate)
    try:
        return float(meter.integrated_loudness(audio))
    except (ValueError, RuntimeError) as e:
        logger.warning(
            "measure_integrated_lufs: pyloudnorm raised %s, returning -inf",
            type(e).__name__,
        )
        return float("-inf")


def write_wav_atomic(
    path: Path | str,
    audio: np.ndarray,
    sample_rate: int,
    *,
    subtype: str = "PCM_16",
) -> None:
    """Write a mono float32 buffer to disk via .partial.wav → rename.

    Atomicity matters for the resume-on-failure CLI driver (plan §11
    failure mode #7).
    """
    p = Path(path)
    if p.suffix != ".wav":
        raise ValueError(f"write_wav_atomic expects .wav path, got {p}")
    tmp = p.with_name(p.stem + ".partial.wav")
    sf.write(str(tmp), audio, sample_rate, subtype=subtype)
    tmp.replace(p)
