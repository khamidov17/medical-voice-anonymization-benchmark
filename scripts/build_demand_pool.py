"""Build a DEMAND-based noise pool for Phase 6 Set D.

DEMAND (Diverse Environments Multichannel Acoustic Noise Database) is
hosted on Zenodo (https://zenodo.org/records/1227121). Each environment
is a single 5-minute recording captured with a 16-microphone array; the
zips contain `ch01.wav` ... `ch16.wav`.

For our office-locked spec we use only the office-relevant environments:
  OOFFICE   — open office
  OMEETING  — meeting room
  OHALLWAY  — office hallway
  PCAFETER  — cafeteria (matches hospital cafeteria background)
  DKITCHEN  — domestic kitchen (matches break-room ambience)
  DLIVING   — domestic living room (matches consultation-room ambience)

Pipeline (per env zip):
  1. Extract ch01.wav (single channel is enough; channels are redundant
     copies of the same scene from different mic positions).
  2. Resample 16 kHz → 24 kHz mono (Phase 6's target SR).
  3. Chunk into ~30 s slices.
  4. Write each slice to data/noise_pool/<env>_<NN>.wav.
  5. Emit data/noise_pool/manifest.json compatible with NoisePool.load.

This bypasses build_noise_pool.py's MUSAN-specific filename heuristic
and VAD gate because DEMAND is recorded as noise BY DESIGN — every
environment is guaranteed contamination-free (no music, no
intelligible speech).
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from medical_bench.noise.corpus import (  # noqa: E402
    NOISE_POOL_VERSION,
    NoiseClip,
    resample_to_24k,
    rms_dbfs,
    write_manifest,
)

OFFICE_ENVIRONMENTS = (
    "OOFFICE",
    "OMEETING",
    "OHALLWAY",
    "PCAFETER",
    "DKITCHEN",
    "DLIVING",
)

CATEGORY_FOR_ENV = {
    "OOFFICE": "office",
    "OMEETING": "office",
    "OHALLWAY": "office",
    "PCAFETER": "conversational",
    "DKITCHEN": "clinical",   # break-room / kitchen ambience
    "DLIVING": "clinical",    # consultation-room ambience
}

CHUNK_SECONDS = 30.0
DEMAND_POOL_VERSION = f"{NOISE_POOL_VERSION}-demand-rev1"

log = logging.getLogger("build_demand_pool")


def find_zip(demand_root: Path, env: str) -> Path | None:
    for name in (f"{env}_16k.zip", f"{env}_48k.zip"):
        p = demand_root / name
        if p.is_file():
            return p
    return None


def extract_channel(zip_path: Path, channel: str = "ch01.wav") -> tuple[np.ndarray, int]:
    """Extract one channel WAV from a DEMAND env zip and return (audio, sr)."""
    with zipfile.ZipFile(zip_path) as z:
        members = z.namelist()
        target = next((m for m in members if m.endswith(channel)), None)
        if target is None:
            # Some zips put files under {env}/ch01.wav, others bare ch01.wav
            target = next((m for m in members if m.endswith("/ch01.wav")), None)
        if target is None:
            raise FileNotFoundError(f"{channel} not in {zip_path.name} ({members[:3]}...)")
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp.write(z.read(target))
            tmp_path = Path(tmp.name)
    try:
        audio, sr = sf.read(str(tmp_path), dtype="float32", always_2d=False)
        if audio.ndim == 2:
            audio = audio.mean(axis=1)
        return audio.astype(np.float32), int(sr)
    finally:
        tmp_path.unlink(missing_ok=True)


def chunk_and_write(
    audio: np.ndarray,
    sr: int,
    *,
    env: str,
    output_dir: Path,
    chunk_seconds: float = CHUNK_SECONDS,
) -> list[NoiseClip]:
    """Split into non-overlapping `chunk_seconds` clips, write to disk, return manifest entries."""
    audio, sr = resample_to_24k(audio, sr)
    n_samples = int(chunk_seconds * sr)
    n_chunks = audio.shape[0] // n_samples
    clips: list[NoiseClip] = []
    output_dir.mkdir(parents=True, exist_ok=True)
    for i in range(n_chunks):
        start = i * n_samples
        end = start + n_samples
        chunk = audio[start:end]
        level = rms_dbfs(chunk)
        if not math.isfinite(level):
            continue
        if level < -65.0 or level > -10.0:
            # Skip digital-silent / clipped chunks. DEMAND quiet rooms
            # (OMEETING, DLIVING) sit at -55 to -61 dBFS — legitimate
            # ambience, not silence (array noise floor ~ -90 dBFS).
            continue
        clip_id = f"demand_{env}_{i:03d}"
        out_path = output_dir / f"{clip_id}.wav"
        sf.write(str(out_path), chunk, sr, subtype="PCM_16")
        clips.append(
            NoiseClip(
                clip_id=clip_id,
                source="demand",
                category=CATEGORY_FOR_ENV.get(env, "ambient"),
                duration_s=chunk.shape[0] / float(sr),
                sample_rate=sr,
                rms_dbfs=level,
                wav_path=str(out_path),
            )
        )
    return clips


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demand-root", type=Path, default=REPO / "data" / "_demand_raw")
    parser.add_argument("--output-dir", type=Path, default=REPO / "data" / "noise_pool")
    parser.add_argument("--chunk-seconds", type=float, default=CHUNK_SECONDS)
    parser.add_argument("--environments", nargs="*", default=list(OFFICE_ENVIRONMENTS))
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

    if args.output_dir.exists():
        shutil.rmtree(args.output_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    all_clips: list[NoiseClip] = []
    for env in args.environments:
        zip_path = find_zip(args.demand_root, env)
        if zip_path is None:
            log.warning("missing DEMAND zip for %s in %s — skipping", env, args.demand_root)
            continue
        log.info("processing %s (%s)", env, zip_path.name)
        audio, sr = extract_channel(zip_path)
        clips = chunk_and_write(audio, sr, env=env, output_dir=args.output_dir,
                                 chunk_seconds=args.chunk_seconds)
        log.info("  → %d clips kept (category=%s)", len(clips),
                 CATEGORY_FOR_ENV.get(env, "ambient"))
        all_clips.extend(clips)

    if not all_clips:
        log.error("no usable DEMAND clips produced — refusing to write empty manifest")
        return 2

    manifest_path = args.output_dir / "manifest.json"
    write_manifest(manifest_path, all_clips, version=DEMAND_POOL_VERSION)
    summary: dict[str, Any] = {}
    for clip in all_clips:
        summary.setdefault(clip.category, 0)
        summary[clip.category] += 1
    log.info("wrote %d clips to %s", len(all_clips), manifest_path)
    log.info("category counts: %s", summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
