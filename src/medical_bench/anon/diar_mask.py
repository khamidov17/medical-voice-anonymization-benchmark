"""Diarization-mask helper for Phase 7 variant (a).

Variant (a) = "speaker diarization + single-speaker anonymization":

  pyannote diarize → for each predicted speaker label:
    1. Build a binary mask = 1.0 during that speaker's predicted segments, 0.0 elsewhere
    2. Multiply the dialog mixture by the mask → masked stream (this speaker
       in the foreground, others silent)
    3. Pass masked stream through cloned-anon `selection`
  Remix = sum of all per-speaker anonymized streams.

In overlap regions, multiple speakers' masks both = 1.0, so the audio is
counted N times across N anonymized streams. The summed remix amplifies
overlap-region energy by N. We accept this as the cost of variant (a) per
the spec; variant (b) uses TSE which separates speakers cleanly.
"""

from __future__ import annotations

from typing import Iterable

import numpy as np


def build_speaker_mask(
    *,
    segments: Iterable,
    label: str,
    n_samples: int,
    sample_rate: int,
    edge_padding_s: float = 0.05,
) -> np.ndarray:
    """Return a `n_samples`-long float32 mask of 1.0 during `label`'s segments.

    `segments` is any iterable of objects with `start_s`, `end_s`, `label`
    attributes (matches medical_bench.anon.diarize.Segment).

    `edge_padding_s` adds a small symmetric pad on both ends of each segment to
    avoid clipping at boundary frames. Default 50 ms.
    """
    mask = np.zeros(n_samples, dtype=np.float32)
    pad = int(round(edge_padding_s * sample_rate))
    for seg in segments:
        if seg.label != label:
            continue
        start = max(0, int(round(seg.start_s * sample_rate)) - pad)
        end = min(n_samples, int(round(seg.end_s * sample_rate)) + pad)
        if end > start:
            mask[start:end] = 1.0
    return mask


def mask_audio(audio: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Element-wise mask. Result has the same length as `audio`."""
    if mask.shape != audio.shape:
        raise ValueError(f"mask shape {mask.shape} != audio shape {audio.shape}")
    return (audio * mask).astype(np.float32, copy=False)
