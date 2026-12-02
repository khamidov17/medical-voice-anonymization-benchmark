#!/usr/bin/env python
"""Phase 6 noise-pool curator.

Mac smoke behavior is intentionally light: if MUSAN is absent, write an empty
manifest and exit 0 so the rest of the code can be tested locally.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from pathlib import Path

import soundfile as sf

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from medical_bench.noise.corpus import (  # noqa: E402
    NOISE_POOL_VERSION,
    empty_manifest,
    filename_is_allowed,
    find_musan_free_sound_root,
    passes_audio_bounds,
    resample_to_24k,
    write_curated_clip,
    write_manifest,
)

log = logging.getLogger("build_noise_pool")

_PHRASE_RE = re.compile(r"\b(the|and|you|hi|hello|yes|no|ok|page|dr)\b", re.I)


class _GateUnavailable(RuntimeError):
    """Raised when a curator gate is requested but its dependency is missing.

    gates that silently fail open let
    contaminated clips through. We now fail FAST when --require-vad or
    --require-asr is set and the dependency isn't actually installed.
    """


def _speech_fraction_vad(audio, sample_rate: int, *, required: bool) -> float:
    try:
        from silero_vad import get_speech_timestamps, load_silero_vad
    except Exception as e:
        msg = f"silero-vad unavailable ({type(e).__name__})"
        if required:
            raise _GateUnavailable(msg + " — install silero-vad or drop --require-vad") from e
        log.warning("%s; skipping VAD gate", msg)
        return 0.0
    model = load_silero_vad(onnx=True)
    stamps = get_speech_timestamps(audio, model, sampling_rate=sample_rate, threshold=0.5)
    speech_samples = sum(int(s["end"]) - int(s["start"]) for s in stamps)
    return speech_samples / max(1, len(audio))


def _transcribe(audio_path: Path, backend: str, *, required: bool) -> str:
    if backend == "none":
        if required:
            raise _GateUnavailable("--require-asr set but --asr-backend=none")
        return ""
    # Heavyweight backends (parakeet-mlx on Mac, nemo-parakeet on L20) are
    # implemented in scripts/asr_backends/ (TODO) once we're past the
    # local Mac smoke. For now requesting either without --require-asr
    # warns and skips; with --require-asr we fail fast.
    if required:
        raise _GateUnavailable(
            f"ASR backend {backend} requested but not yet wired in the local "
            f"curator (drop --require-asr to proceed without ASR)"
        )
    log.warning("ASR backend %s requested but not yet wired in the local curator; skipping ASR", backend)
    return ""


def _asr_rejects(transcript: str) -> bool:
    words = re.findall(r"[A-Za-z]+", transcript)
    return len(words) >= 2 or _PHRASE_RE.search(transcript) is not None


def main() -> int:
    parser = argparse.ArgumentParser(description="Build Phase 6 MUSAN ambient-noise pool.")
    parser.add_argument("--musan-root", type=Path, default=REPO / "data" / "_musan_raw")
    parser.add_argument("--output-dir", type=Path, default=REPO / "data" / "noise_pool")
    parser.add_argument(
        "--asr-backend",
        choices=["none", "parakeet-mlx", "nemo-parakeet"],
        default="none",
    )
    parser.add_argument(
        "--require-vad",
        action="store_true",
        help="Fail fast if silero-vad is not installed.",
    )
    parser.add_argument(
        "--require-asr",
        action="store_true",
        help="Fail fast if the chosen --asr-backend is not yet wired in.",
    )
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    args.musan_root = args.musan_root.resolve()
    args.output_dir = args.output_dir.resolve()

    # if --require-* flags are set,
    # PREFLIGHT them BEFORE the MUSAN check too — a missing dependency must
    # fail the run regardless of whether there's anything to curate.
    if args.require_vad:
        try:
            import silero_vad  # noqa: F401
        except Exception as e:
            log.error("--require-vad set but silero-vad not importable: %s: %s",
                      type(e).__name__, e)
            return 2
    if args.require_asr:
        # ALL ASR backends are currently
        # unwired in the local curator (none / parakeet-mlx / nemo-parakeet).
        # Until one is implemented, --require-asr must fail fast for every
        # choice — otherwise the MUSAN-missing shortcut silently emits an
        # empty manifest with exit 0.
        log.error(
            "--require-asr set but no ASR backend is wired in the local curator yet "
            "(--asr-backend=%s). Implement an ASR backend or drop --require-asr.",
            args.asr_backend,
        )
        return 2

    free_sound = find_musan_free_sound_root(args.musan_root)
    if free_sound is None:
        log.info("no MUSAN found, writing empty manifest")
        empty_manifest(args.output_dir)
        return 0

    clips = []
    rejected = []
    counters = {
        "seen": 0,
        "filename": 0,
        "audio_bounds": 0,
        "vad": 0,
        "asr": 0,
        "accepted": 0,
    }
    wavs = sorted(free_sound.glob("*.wav"))
    if args.limit is not None:
        wavs = wavs[: args.limit]

    for wav_path in wavs:
        counters["seen"] += 1
        rel = str(wav_path)
        if not filename_is_allowed(wav_path):
            counters["filename"] += 1
            rejected.append({"path": rel, "reason": "filename_prefilter"})
            continue
        try:
            audio, sr = sf.read(str(wav_path), dtype="float32", always_2d=False)
            audio, sr = resample_to_24k(audio, int(sr))
            ok, reason, _level = passes_audio_bounds(audio, sr)
            if not ok:
                counters["audio_bounds"] += 1
                rejected.append({"path": rel, "reason": reason})
                continue
            vad_fraction = _speech_fraction_vad(audio, sr, required=args.require_vad)
            if vad_fraction > 0.05:
                counters["vad"] += 1
                rejected.append({"path": rel, "reason": "vad_speech", "speech_fraction": vad_fraction})
                continue
            transcript = _transcribe(wav_path, args.asr_backend, required=args.require_asr)
            if transcript and _asr_rejects(transcript):
                counters["asr"] += 1
                rejected.append({"path": rel, "reason": "asr_speech", "transcript": transcript})
                continue
            clips.append(write_curated_clip(wav_path, args.output_dir))
            counters["accepted"] += 1
        except _GateUnavailable:
            # Don't swallow this — required gate is unavailable, the whole
            # run is broken.
            raise
        except Exception as e:
            counters["audio_bounds"] += 1
            rejected.append({"path": rel, "reason": f"error:{type(e).__name__}", "detail": str(e)})
            log.warning("rejected %s: %s", wav_path, e)

    write_manifest(args.output_dir / "manifest.json", clips, version=NOISE_POOL_VERSION)
    rejected_payload = {
        "version": NOISE_POOL_VERSION,
        "counters": counters,
        "rejected": rejected,
    }
    (args.output_dir / "rejected_clips.json").write_text(json.dumps(rejected_payload, indent=2))
    log.info("noise pool done: accepted=%d rejected=%d", len(clips), len(rejected))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
