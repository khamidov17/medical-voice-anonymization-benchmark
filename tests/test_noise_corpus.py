from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from medical_bench.noise.corpus import (
    NoiseClip,
    NoisePool,
    filename_is_allowed,
    passes_audio_bounds,
    resample_to_24k,
    write_curated_clip,
    write_manifest,
)


def _clip(i: int, wav_path: str | None = None) -> NoiseClip:
    return NoiseClip(
        clip_id=f"clip-{i}",
        source="musan",
        category="ambient",
        duration_s=4.0,
        sample_rate=24000,
        rms_dbfs=-30.0,
        wav_path=wav_path or f"clip-{i}.wav",
    )


def test_noise_clip_dataclass_schema() -> None:
    clip = _clip(1)
    assert asdict(clip) == {
        "clip_id": "clip-1",
        "source": "musan",
        "category": "ambient",
        "duration_s": 4.0,
        "sample_rate": 24000,
        "rms_dbfs": -30.0,
        "wav_path": "clip-1.wav",
    }


def test_manifest_round_trip(tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.json"
    write_manifest(manifest, [_clip(1), _clip(2)])
    payload = json.loads(manifest.read_text())
    assert payload["version"] == "phase6-rev2"
    assert payload["n_clips"] == 2
    pool = NoisePool.load(manifest)
    assert pool.version == "phase6-rev2"
    assert pool.clips == [_clip(1), _clip(2)]


@pytest.mark.parametrize("name", ["speech_001.wav", "voice_xyz.wav", "talk_room.wav", "phone.wav"])
def test_filename_prefilter_rejects_speech_like_names(name: str) -> None:
    assert not filename_is_allowed(name)


def test_rms_bound_filter_rejects_too_quiet_and_too_loud() -> None:
    sr = 24000
    quiet = np.full(sr * 4, 10 ** (-60 / 20), dtype=np.float32)
    loud = np.full(sr * 4, 10 ** (-5 / 20), dtype=np.float32)
    ok, reason, _ = passes_audio_bounds(quiet, sr)
    assert not ok and reason == "rms_too_low"
    ok, reason, _ = passes_audio_bounds(loud, sr)
    assert not ok and reason == "rms_too_high"


def test_duration_filter_rejects_short_clip() -> None:
    ok, reason, _ = passes_audio_bounds(np.full(24000 * 2, 0.03, dtype=np.float32), 24000)
    assert not ok and reason == "duration_lt_3s"


def test_resample_16khz_to_24khz() -> None:
    audio = np.linspace(-0.1, 0.1, 16000, dtype=np.float32)
    out, sr = resample_to_24k(audio, 16000)
    assert sr == 24000
    assert out.shape[0] == 24000


def test_write_curated_clip_resamples_to_24k(tmp_path: Path) -> None:
    src = tmp_path / "office.wav"
    sf.write(src, np.full(16000 * 4, 0.03, dtype=np.float32), 16000)
    clip = write_curated_clip(src, tmp_path / "pool", clip_id="office-test")
    assert clip.sample_rate == 24000
    assert Path(clip.wav_path).is_file()
    _audio, sr = sf.read(clip.wav_path)
    assert sr == 24000


def test_pick_for_is_deterministic_for_same_seed() -> None:
    pool = NoisePool(version="phase6-rev2", clips=[_clip(i) for i in range(5)])
    assert pool.pick_for("same-seed") == pool.pick_for("same-seed")


def test_pick_for_is_uniformish_over_many_seeds() -> None:
    pool = NoisePool(version="phase6-rev2", clips=[_clip(i) for i in range(8)])
    counts = {c.clip_id: 0 for c in pool.clips}
    for i in range(800):
        counts[pool.pick_for(f"seed-{i}").clip_id] += 1
    assert all(v > 60 for v in counts.values())
    assert all(v < 140 for v in counts.values())
