"""Reference-clip picking for predicted diarization clusters."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf

from medical_bench.anon.diarize import Segment
from medical_bench.anon.tse import SAMPLE_RATE, read_mono_wav


REF_DURATION_S = 5.0


def _rms(audio: np.ndarray) -> float:
    if audio.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(audio.astype(np.float64)))))


def _label_chunks(
    audio: np.ndarray,
    segments: list[Segment],
    label: str,
    *,
    sample_rate: int,
) -> list[np.ndarray]:
    chunks: list[np.ndarray] = []
    for seg in sorted((s for s in segments if s.label == label), key=lambda s: s.start_s):
        start = max(0, int(round(seg.start_s * sample_rate)))
        end = min(audio.shape[0], int(round(seg.end_s * sample_rate)))
        if end > start:
            chunks.append(audio[start:end])
    if not chunks:
        raise ValueError(f"no diarization segments for label {label!r}")
    return [c.astype(np.float32, copy=False) for c in chunks]


def pick_centroid_ref(
    audio: np.ndarray,
    segments: list[Segment],
    label: str,
    *,
    sample_rate: int = SAMPLE_RATE,
    duration_s: float = REF_DURATION_S,
    hop_s: float = 0.25,
) -> np.ndarray:
    """Pick the highest-RMS `duration_s` window from a speaker cluster.

    Segments for `label` are concatenated first, matching the rev-3 plan's
    cluster-level reference selection. If the cluster is shorter than the
    requested duration, the highest-RMS contiguous segment is returned.
    """
    win = int(round(duration_s * sample_rate))
    if win <= 0:
        raise ValueError(f"duration_s must be > 0, got {duration_s}")
    chunks = _label_chunks(audio, segments, label, sample_rate=sample_rate)
    if max(c.shape[0] for c in chunks) < win:
        return max(chunks, key=lambda c: (c.shape[0], _rms(c))).astype(np.float32, copy=False)

    cluster = np.concatenate(chunks).astype(np.float32, copy=False)
    if cluster.shape[0] <= win:
        return cluster.astype(np.float32, copy=False)

    # Exact sliding-window energy with cumulative sums. `hop_s` is retained
    # for API compatibility but the corpus clips are small enough that
    # sample-accurate selection is simpler and deterministic.
    sq = np.square(cluster.astype(np.float64))
    csum = np.concatenate(([0.0], np.cumsum(sq)))
    energies = csum[win:] - csum[:-win]
    best_start = int(np.argmax(energies))
    return cluster[best_start : best_start + win].astype(np.float32, copy=False)


def pick_centroid_ref_from_wav(
    wav_path: Path | str,
    segments: list[Segment],
    label: str,
    *,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    return pick_centroid_ref(
        read_mono_wav(wav_path, expected_sample_rate=sample_rate),
        segments,
        label,
        sample_rate=sample_rate,
    )


def write_ref_clip(path: Path | str, audio: np.ndarray, *, sample_rate: int = SAMPLE_RATE) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(p), np.asarray(audio, dtype=np.float32), sample_rate, subtype="PCM_16")
    return p
