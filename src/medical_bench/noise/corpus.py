"""Noise-pool manifest and curation helpers for Phase 6."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import uuid
from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any


def _unique_partial(path: Path, suffix: str) -> Path:
    """PID+UUID-scoped partial path.

    `path.stem.{pid}.{uuid8}.partial{suffix}` so concurrent curator runs
    can't collide on the same temp file.
    """
    return path.with_name(f"{path.stem}.{os.getpid()}.{uuid.uuid4().hex[:8]}.partial{suffix}")

import numpy as np
import soundfile as sf

NOISE_POOL_VERSION = "phase6-rev2"
TARGET_SAMPLE_RATE = 24000
MIN_DURATION_S = 3.0
MIN_RMS_DBFS = -50.0
MAX_RMS_DBFS = -10.0

_BAD_NAME_RE = re.compile(
    r"(speech|talk|voice|phone|traffic|siren|music|dog|cat|bird|engine)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class NoiseClip:
    clip_id: str
    source: str
    category: str | None
    duration_s: float
    sample_rate: int
    rms_dbfs: float
    wav_path: str


class NoisePool:
    version: str
    clips: list[NoiseClip]

    def __init__(self, *, version: str, clips: list[NoiseClip]) -> None:
        self.version = version
        self.clips = list(clips)

    @classmethod
    def load(cls, manifest_path: Path) -> "NoisePool":
        payload = json.loads(Path(manifest_path).read_text())
        clips = [NoiseClip(**row) for row in payload.get("clips", [])]
        return cls(version=str(payload["version"]), clips=clips)

    def to_manifest(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "n_clips": len(self.clips),
            "clips": [asdict(c) for c in self.clips],
        }

    def save(self, manifest_path: Path) -> None:
        write_manifest(manifest_path, self.clips, version=self.version)

    def pick_for(self, seed_str: str) -> NoiseClip:
        if not self.clips:
            raise ValueError("noise pool is empty")
        seed = int(hashlib.md5(seed_str.encode()).hexdigest(), 16)
        return self.clips[seed % len(self.clips)]


def write_manifest(
    manifest_path: Path,
    clips: list[NoiseClip],
    *,
    version: str = NOISE_POOL_VERSION,
) -> None:
    pool = NoisePool(version=version, clips=clips)
    payload = pool.to_manifest()
    path = Path(manifest_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _unique_partial(path, ".json")
    tmp.write_text(json.dumps(payload, indent=2, allow_nan=False))
    tmp.replace(path)


def filename_is_allowed(path: Path | str) -> bool:
    return _BAD_NAME_RE.search(Path(path).name) is None


def rms_dbfs(audio: np.ndarray) -> float:
    if audio.size == 0:
        return float("-inf")
    rms = float(np.sqrt(np.mean(np.square(audio.astype(np.float64)))))
    if rms <= 0.0:
        return float("-inf")
    return 20.0 * math.log10(rms)


def passes_audio_bounds(
    audio: np.ndarray,
    sample_rate: int,
    *,
    min_duration_s: float = MIN_DURATION_S,
    min_rms_dbfs: float = MIN_RMS_DBFS,
    max_rms_dbfs: float = MAX_RMS_DBFS,
) -> tuple[bool, str | None, float]:
    duration_s = audio.shape[0] / float(sample_rate) if sample_rate else 0.0
    level = rms_dbfs(audio)
    if duration_s < min_duration_s:
        return False, "duration_lt_3s", level
    if level < min_rms_dbfs:
        return False, "rms_too_low", level
    if level > max_rms_dbfs:
        return False, "rms_too_high", level
    return True, None, level


def to_mono_float32(audio: np.ndarray) -> np.ndarray:
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr.mean(axis=1)
    if arr.ndim != 1:
        raise ValueError(f"expected mono/stereo audio, got shape {arr.shape}")
    return arr.astype(np.float32, copy=False)


def resample_to_24k(audio: np.ndarray, sample_rate: int) -> tuple[np.ndarray, int]:
    audio = to_mono_float32(audio)
    if sample_rate == TARGET_SAMPLE_RATE:
        return audio, sample_rate
    try:
        from scipy.signal import resample_poly

        frac = Fraction(TARGET_SAMPLE_RATE, sample_rate)
        out = resample_poly(audio, frac.numerator, frac.denominator)
    except Exception:
        # Fallback is only for tests/minimal environments; scipy is preferred.
        duration = audio.shape[0] / float(sample_rate)
        n_out = int(round(duration * TARGET_SAMPLE_RATE))
        x_old = np.linspace(0.0, duration, num=audio.shape[0], endpoint=False)
        x_new = np.linspace(0.0, duration, num=n_out, endpoint=False)
        out = np.interp(x_new, x_old, audio).astype(np.float32)
    return np.asarray(out, dtype=np.float32), TARGET_SAMPLE_RATE


def infer_category(path: Path | str) -> str:
    name = Path(path).name.lower()
    if any(k in name for k in ("office", "keyboard", "typing", "paper")):
        return "office"
    if any(k in name for k in ("clinic", "hospital", "medical")):
        return "clinical"
    if any(k in name for k in ("murmur", "crowd", "conversation")):
        return "conversational"
    return "ambient"


def clip_id_for(path: Path | str) -> str:
    stem = Path(path).stem.replace("_", "-")
    return f"musan_noise-free-sound-{stem}"


def write_curated_clip(
    src_wav: Path,
    output_dir: Path,
    *,
    clip_id: str | None = None,
) -> NoiseClip:
    audio, sr = sf.read(str(src_wav), dtype="float32", always_2d=False)
    audio, sr = resample_to_24k(audio, int(sr))
    ok, reason, level = passes_audio_bounds(audio, sr)
    if not ok:
        raise ValueError(f"{src_wav} failed audio bounds: {reason}")
    cid = clip_id or clip_id_for(src_wav)
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / f"{cid}.wav"
    tmp = _unique_partial(out_path, out_path.suffix)
    sf.write(str(tmp), audio, sr, subtype="PCM_16")
    tmp.replace(out_path)
    return NoiseClip(
        clip_id=cid,
        source="musan",
        category=infer_category(src_wav),
        duration_s=audio.shape[0] / float(sr),
        sample_rate=sr,
        rms_dbfs=level,
        wav_path=str(out_path),
    )


def empty_manifest(output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    write_manifest(output_dir / "manifest.json", [])
    rejected = {"version": NOISE_POOL_VERSION, "rejected": [], "counters": {"no_musan": 1}}
    out_path = output_dir / "rejected_clips.json"
    tmp = _unique_partial(out_path, ".json")
    tmp.write_text(json.dumps(rejected, indent=2))
    tmp.replace(out_path)


def find_musan_free_sound_root(musan_root: Path) -> Path | None:
    candidates = [
        musan_root / "MUSAN" / "noise" / "free-sound",
        musan_root / "musan" / "noise" / "free-sound",
        musan_root / "noise" / "free-sound",
        musan_root,
    ]
    for c in candidates:
        if c.is_dir() and any(c.glob("*.wav")):
            return c
    return None


def copy_if_already_curated(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = _unique_partial(dst, dst.suffix)
    shutil.copyfile(src, tmp)
    tmp.replace(dst)
