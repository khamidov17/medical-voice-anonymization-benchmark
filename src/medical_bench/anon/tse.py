"""WeSep target-speaker extraction wrapper for Phase 7."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf


SAMPLE_RATE = 24_000
DEFAULT_TSE_MODEL = "english"  # WeSep Hub key for bsrnn_ecapa_vox1
WESEP_INTERNAL_SR = 16_000     # bsrnn_ecapa_vox1 was trained at 16 kHz
WESEP_CHUNK_SECONDS = 60.0     # 60 s on L20-48 GB is safe; fewer chunks = less overhead
SILENCE_RMS_DBFS = -50.0


def read_mono_wav(path: Path | str, *, expected_sample_rate: int = SAMPLE_RATE,
                  resample: bool = True) -> np.ndarray:
    audio, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if audio.ndim == 2:
        if audio.shape[1] != 1:
            audio = audio.mean(axis=1)
        else:
            audio = audio[:, 0]
    if sr != expected_sample_rate:
        if not resample:
            raise ValueError(f"sample-rate mismatch at {path}: expected {expected_sample_rate}, got {sr}")
        try:
            import resampy
            audio = resampy.resample(audio.astype(np.float32), sr, expected_sample_rate)
        except ImportError:
            from scipy.signal import resample_poly
            from math import gcd
            g = gcd(int(sr), int(expected_sample_rate))
            up = int(expected_sample_rate) // g
            down = int(sr) // g
            audio = resample_poly(audio.astype(np.float32), up, down)
    return audio.astype(np.float32, copy=False)


def rms_dbfs(audio: np.ndarray) -> float:
    if audio.size == 0:
        return float("-inf")
    rms = float(np.sqrt(np.mean(np.square(audio.astype(np.float64)))))
    if rms <= 0.0:
        return float("-inf")
    return 20.0 * math.log10(rms)


def is_silent(audio: np.ndarray, *, threshold_dbfs: float = SILENCE_RMS_DBFS) -> bool:
    return rms_dbfs(np.asarray(audio)) < threshold_dbfs


def _validate_audio(audio: np.ndarray, name: str) -> np.ndarray:
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be mono 1-D, got shape {arr.shape}")
    if arr.size == 0:
        raise ValueError(f"{name} must not be empty")
    if is_silent(arr):
        raise ValueError(f"{name} is silent or below {SILENCE_RMS_DBFS:.0f} dBFS")
    return arr


def normalize_tse_output(output: np.ndarray, target_len: int) -> np.ndarray:
    """Return mono float32 output exactly `target_len` samples long."""
    arr = np.asarray(output, dtype=np.float32)
    if arr.ndim == 2:
        if arr.shape[1] != 1:
            raise ValueError(f"TSE output must be mono, got shape {arr.shape}")
        arr = arr[:, 0]
    if arr.ndim != 1:
        raise ValueError(f"TSE output must be mono 1-D, got shape {arr.shape}")
    if arr.shape[0] > target_len:
        arr = arr[:target_len]
    elif arr.shape[0] < target_len:
        arr = np.pad(arr, (0, target_len - arr.shape[0]))
    return arr.astype(np.float32, copy=False)


class WeSepTSE:
    """Lazy adapter around WeSep's bsrnn_ecapa_vox1 pretrained extractor.

    WeSep's real API:
      load_model("english") → Extractor
      extractor.extract_speech_from_pcm(pcm_mix, sr_mix, pcm_enroll, sr_enroll)
    Returns a torch.Tensor of shape (1, T) at the model's resample_rate (16 kHz).
    Our pipeline operates at 24 kHz, so we resample on the way out.
    """

    def __init__(self, model_name: str = DEFAULT_TSE_MODEL, *, model: Any | None = None,
                 device: str | None = None) -> None:
        self.model_name = model_name
        self._model = model
        self._device = device

    def _load(self) -> Any:
        if self._model is None:
            try:
                from wesep.cli.extractor import load_model
            except ImportError as e:
                raise ImportError(
                    "WeSep is not installed or its extractor API is unavailable; "
                    "install/configure WeSep before running Phase 7."
                ) from e
            self._model = load_model(self.model_name)
            if self._device is None:
                import torch
                self._device = "cuda" if torch.cuda.is_available() else "cpu"
            self._model.set_device(self._device)
        return self._model

    def extract(
        self,
        mixture: np.ndarray,
        reference: np.ndarray,
        *,
        sample_rate: int = SAMPLE_RATE,
    ) -> np.ndarray:
        import torch
        mix = _validate_audio(mixture, "mixture")
        ref = np.asarray(reference, dtype=np.float32)
        if ref.ndim != 1 or ref.size == 0:
            raise ValueError(f"reference must be mono 1-D non-empty, got shape {ref.shape}")
        if is_silent(ref):
            peak = float(np.abs(ref).max())
            if peak > 0.0:
                ref = ref / peak * 0.5
            else:
                ref = mix.copy()

        model = self._load()
        target_len = mix.shape[0]
        internal_sr = model.resample_rate  # 16 000 Hz

        # Resample mix + ref ONCE to WeSep's native rate instead of per-chunk.
        if sample_rate != internal_sr:
            try:
                import resampy
                mix_i = resampy.resample(mix, sample_rate, internal_sr).astype(np.float32)
                ref_i = resampy.resample(ref, sample_rate, internal_sr).astype(np.float32)
            except ImportError:
                from scipy.signal import resample_poly
                from math import gcd
                g = gcd(int(sample_rate), int(internal_sr))
                up, down = int(internal_sr) // g, int(sample_rate) // g
                mix_i = resample_poly(mix, up, down).astype(np.float32)
                ref_i = resample_poly(ref, up, down).astype(np.float32)
        else:
            mix_i, ref_i = mix, ref

        # WeSep BSRNN n_fft=512 → minimum meaningful input is 513 samples at native rate.
        chunk_samples = int(WESEP_CHUNK_SECONDS * internal_sr)
        min_chunk = 513
        target_len_i = mix_i.shape[0]

        out_pieces_i: list[np.ndarray] = []
        pcm_ref = torch.from_numpy(ref_i).unsqueeze(0)

        for start in range(0, target_len_i, chunk_samples):
            end = min(start + chunk_samples, target_len_i)
            chunk = mix_i[start:end]
            if chunk.size == 0:
                continue
            if is_silent(chunk):
                out_pieces_i.append(np.zeros(end - start, dtype=np.float32))
                continue
            if chunk.shape[0] < min_chunk:
                chunk = np.pad(chunk, (0, min_chunk - chunk.shape[0]))
            pcm_mix = torch.from_numpy(chunk).unsqueeze(0)
            # inference_mode is faster than no_grad and safe for inference.
            with torch.inference_mode():
                out = model.extract_speech_from_pcm(pcm_mix, internal_sr, pcm_ref, internal_sr)
            if out is None:
                out_pieces_i.append(np.zeros(end - start, dtype=np.float32))
                continue
            arr = out.detach().cpu().numpy()
            if arr.ndim == 2:
                arr = arr[0]
            # Trim/pad to chunk length at internal rate.
            exp = end - start
            arr = arr[:exp] if arr.shape[0] >= exp else np.pad(arr, (0, exp - arr.shape[0]))
            out_pieces_i.append(arr.astype(np.float32))

        # Concatenate at internal rate, then resample ONCE back to pipeline rate.
        full_i = np.concatenate(out_pieces_i) if out_pieces_i else np.zeros(target_len_i, dtype=np.float32)
        if sample_rate != internal_sr:
            try:
                import resampy
                full = resampy.resample(full_i, internal_sr, sample_rate).astype(np.float32)
            except ImportError:
                from scipy.signal import resample_poly
                from math import gcd
                g = gcd(int(internal_sr), int(sample_rate))
                up, down = int(sample_rate) // g, int(internal_sr) // g
                full = resample_poly(full_i, up, down).astype(np.float32)
        else:
            full = full_i

        # Single cache flush after the entire dialog, not per chunk.
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        return normalize_tse_output(full, target_len)

    def __call__(
        self,
        mixture: np.ndarray,
        reference: np.ndarray,
        *,
        sample_rate: int = SAMPLE_RATE,
    ) -> np.ndarray:
        return self.extract(mixture, reference, sample_rate=sample_rate)
