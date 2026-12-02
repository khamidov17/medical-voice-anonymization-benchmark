"""Shared N× TSE + cloned-anon + remix pipeline for Phase 7."""

from __future__ import annotations

import enum
import hashlib
import json
import os
import tempfile
import traceback
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


class AnonStatus(str, enum.Enum):
    """Outcome of a single `process_dialog` call.

    The runner uses this to count rendered / skipped / failed correctly —
    a None return previously conflated skip and failure.
    """

    RENDERED = "rendered"
    SKIPPED_RESUME = "skipped_resume"
    FAILED = "failed"


class SilentTSEFailure(RuntimeError):
    """Per-speaker TSE produced silence twice in a row.

    Raised AFTER the per-speaker retry has already happened (see inner loop
    in `_process_once`). Marker class — the outer `process_dialog` retry
    loop does NOT re-try on this because silent TSE is deterministic for
    a given (mixture, ref) pair, so retrying the whole pipeline can't help.
    """

import numpy as np
import soundfile as sf

from medical_bench.anon.diar_mask import build_speaker_mask, mask_audio
from medical_bench.anon.diarize import DEFAULT_DIAR_MODEL, Segment, write_segments_rttm
from medical_bench.anon.ref_centroid import pick_centroid_ref, write_ref_clip
from medical_bench.anon.tse import DEFAULT_TSE_MODEL, SAMPLE_RATE, is_silent, read_mono_wav
from medical_bench.anon.wrapper_client import run_anon
from medical_bench.overlap.mixer import PEAK_DBFS_CEILING, deterministic_peak_scale


CODE_REVISION = "phase7-rev4"
ANON_ENGINE = "selection"

# Variant names. The pipeline supports three:
#   diar_mask : variant (a) — pyannote diarize → mask each speaker's segments
#               → cloned-anon per masked stream → sum-remix. NO TSE.
#   predicted : variant (b) — pyannote diarize → centroid ref clip per speaker
#               → N× WeSep TSE → cloned-anon per stream → sum-remix.
#   oracle    : best-case (b) ceiling — ground-truth ref clip + speaker count
#               from voice_assignments.jsonl, N× WeSep TSE, otherwise same as
#               predicted. Reported alongside predicted to quantify the cost
#               of diarization error.


@dataclass(frozen=True)
class SpeakerPlan:
    speaker_id: str
    ref_wav_path: Path
    ref_kind: str
    source_label: str | None = None
    duration_s: float | None = None


@dataclass
class AnonResult:
    dialog_id: str
    source_set: str
    variant: str
    sample_rate: int
    n_speakers: int
    output_wav: Path
    timing_json: Path
    selection_run_id: str
    status: AnonStatus = AnonStatus.RENDERED
    speakers: list[SpeakerPlan] = field(default_factory=list)


def _seed_for(dialog_id: str, variant: str, speaker_id: str) -> str:
    return hashlib.md5(f"{dialog_id}::{variant}::{speaker_id}".encode()).hexdigest()


def _safe_dialog_name(dialog_id: str) -> str:
    return dialog_id.replace("::", "__")


def _smooth_mask(mask: np.ndarray, *, sample_rate: int, fade_s: float = 0.02) -> np.ndarray:
    """Box-smooth a binary mask into short ramps at its edges to avoid clicks.

    Used to re-apply a speaker mask to an anonymized stream: the neural vocoder
    fills the silent (non-segment) regions with low-level hallucinated audio, so
    multiplying by the (smoothed) mask zeros those regions back out while the
    ramps prevent boundary discontinuities.
    """
    fade = max(1, int(fade_s * sample_rate))
    if fade <= 1:
        return mask.astype(np.float32, copy=False)
    box = np.ones(fade, dtype=np.float32) / fade
    smoothed = np.convolve(mask.astype(np.float32), box, mode="same")
    return np.clip(smoothed, 0.0, 1.0).astype(np.float32)


def _fill_mask_gaps(
    mask: np.ndarray,
    other_mask: np.ndarray,
    *,
    sample_rate: int,
    max_gap_s: float = 0.4,
) -> np.ndarray:
    """Close short 0-gaps inside a speaker mask, unless another speaker talks there.

    The diarizer fragments one continuous turn into pieces separated by sub-second
    gaps. For the target variant those gaps would replay the ORIGINAL (un-anonymized)
    voice mid-sentence, so we bridge gaps shorter than ``max_gap_s`` — but never one
    that overlaps ``other_mask`` (another speaker), which must stay untouched.
    """
    out = mask.astype(np.float32, copy=True)
    ones = np.flatnonzero(out > 0.5)
    if ones.size == 0:
        return out
    max_gap = int(round(max_gap_s * sample_rate))
    for gi in np.flatnonzero(np.diff(ones) > 1):
        a = ones[gi] + 1
        b = ones[gi + 1]
        if (b - a) <= max_gap and not np.any(other_mask[a:b] > 0.5):
            out[a:b] = 1.0
    return out


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.stem}.{os.getpid()}.{uuid.uuid4().hex}.partial{path.suffix}")
    tmp.write_text(json.dumps(payload, indent=2, allow_nan=False))
    tmp.replace(path)


def _atomic_write_wav(path: Path, audio: np.ndarray, sample_rate: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.stem}.{os.getpid()}.{uuid.uuid4().hex}.partial{path.suffix}")
    sf.write(str(tmp), np.asarray(audio, dtype=np.float32), sample_rate, subtype="PCM_16")
    tmp.replace(path)


def _write_failure(out_dir: Path, dialog_id: str, exc: Exception, tb: str) -> Path:
    sentinel = out_dir.parent / f"{out_dir.name}.failed.json"
    payload = {
        "dialog_id": dialog_id,
        "code_revision": CODE_REVISION,
        "error_type": type(exc).__name__,
        "message": str(exc),
        "traceback": tb,
    }
    _atomic_write_json(sentinel, payload)
    return sentinel


def _remove_dialog_artifacts(out_dir: Path) -> None:
    for name in ("dialog.wav", "timing.json", "diar_pred.rttm"):
        try:
            (out_dir / name).unlink()
        except FileNotFoundError:
            pass
        except OSError:
            pass
    # Clean partials and any per-speaker target wavs from a prior attempt.
    for pattern in ("*.partial*", "target_*.wav"):
        for f in out_dir.glob(pattern):
            try:
                f.unlink()
            except OSError:
                pass


def output_valid(
    out_dir: Path,
    *,
    variant: str,
    source_set: str,
    anon_engine: str | None = None,
    enroll_mode: str | None = None,
) -> bool:
    timing = out_dir / "timing.json"
    if not timing.is_file():
        return False
    try:
        payload = json.loads(timing.read_text())
    except (OSError, json.JSONDecodeError):
        return False
    if not (
        payload.get("code_revision") == CODE_REVISION
        and payload.get("anon_variant") == variant
        and payload.get("source_set") == source_set
    ):
        return False
    if anon_engine is not None and payload.get("anon_engine") != anon_engine:
        return False
    # Phase 7b: a heldout_real re-run must not accept a heldout_synth /
    # selfmatch output (or vice versa) as already-done.
    if enroll_mode is not None and payload.get("enroll_mode") != enroll_mode:
        return False
    if variant == "target":
        # Target writes one wav per speaker; all listed files must exist.
        target_files = payload.get("target_files") or {}
        if not target_files:
            return False
        return all((out_dir / fn).is_file() for fn in target_files.values())
    return (out_dir / "dialog.wav").is_file()


def _call_tse(
    tse: Any,
    mixture: np.ndarray,
    reference: np.ndarray,
    *,
    sample_rate: int,
) -> np.ndarray:
    if hasattr(tse, "extract"):
        return tse.extract(mixture, reference, sample_rate=sample_rate)
    return tse(mixture, reference, sample_rate=sample_rate)


def _call_wrapper(
    wrapper: Any,
    *,
    engine: str,
    in_wav: Path,
    out_wav: Path,
    cloned_anon_root: Path,
    seed: str,
    timeout_s: int,
) -> None:
    if hasattr(wrapper, "run_anon"):
        wrapper.run_anon(engine, in_wav, out_wav, cloned_anon_root, timeout_s=timeout_s, seed=seed)
    else:
        wrapper(engine, in_wav, out_wav, cloned_anon_root, timeout_s=timeout_s, seed=seed)


def _segments_to_json(segments: list[Segment]) -> list[dict[str, Any]]:
    return [{"start_s": s.start_s, "end_s": s.end_s, "label": s.label} for s in segments]


def _segments_from_json(payload: list[dict[str, Any]]) -> list[Segment]:
    return [Segment(start_s=float(d["start_s"]), end_s=float(d["end_s"]), label=str(d["label"])) for d in payload]


def _predicted_speakers(
    *,
    dialog_wav: Path,
    dialog_id: str,
    out_dir: Path,
    temp_dir: Path,
    mixture: np.ndarray,
    sample_rate: int,
    diarizer: Any,
    diar_cache_dir: Path | None = None,
) -> tuple[list[SpeakerPlan], list[Segment], Path]:
    # Diarization is identical across variants/engines for a given audio file,
    # so cache it once and reuse. Cache key = the source rel path (passed in via
    # diar_cache_dir), which already distinguishes set_a vs set_b/overlap_20 etc.
    cache_file = (diar_cache_dir / "segments.json") if diar_cache_dir is not None else None
    segments: list[Segment] | None = None
    if cache_file is not None and cache_file.is_file():
        try:
            segments = _segments_from_json(json.loads(cache_file.read_text())["segments"])
        except (OSError, json.JSONDecodeError, KeyError, ValueError, TypeError):
            segments = None  # corrupt cache → recompute
    if segments is None:
        if hasattr(diarizer, "diarize"):
            segments = diarizer.diarize(dialog_wav, num_speakers=None)
        else:
            segments = diarizer(dialog_wav, num_speakers=None)
        if cache_file is not None and segments:
            _atomic_write_json(cache_file, {"dialog_id": dialog_id, "segments": _segments_to_json(segments)})
    labels = sorted({s.label for s in segments})
    if not labels:
        raise ValueError("predicted diarization produced no speaker labels")
    speakers: list[SpeakerPlan] = []
    for i, label in enumerate(labels):
        speaker_id = f"SPK_{i}"
        ref_audio = pick_centroid_ref(mixture, segments, label, sample_rate=sample_rate)
        ref_path = temp_dir / f"{speaker_id}_{uuid.uuid4().hex}_ref.wav"
        write_ref_clip(ref_path, ref_audio, sample_rate=sample_rate)
        dur = sum(s.duration_s for s in segments if s.label == label)
        speakers.append(
            SpeakerPlan(
                speaker_id=speaker_id,
                ref_wav_path=ref_path,
                ref_kind="diarization_cluster_centroid",
                source_label=label,
                duration_s=float(dur),
            )
        )
    rttm_path = out_dir / "diar_pred.rttm"
    return speakers, segments, rttm_path


# Enrollment modes for the oracle variant (Phase 7b, protocol).
#   selfmatch     : the exact TTS prompt clip (ref_wav_path) — best-case ceiling.
#   heldout_real  : a different REAL LibriSpeech utterance of the same speaker.
#   heldout_synth : that held-out utterance re-synthesized via CosyVoice (matched domain).
# heldout_* is protocol-faithful (enrollment ≠ the clip TSE is asked to match).
ENROLL_MODES = ("selfmatch", "heldout_real", "heldout_synth")
DEFAULT_ENROLL_MODE = "heldout_real"
_ENROLL_KEY = {
    "selfmatch": "ref_wav_path",
    "heldout_real": "enroll_real_wav_path",
    "heldout_synth": "enroll_synth_wav_path",
}
_ENROLL_REF_KIND = {
    "selfmatch": "selfmatch_prompt",
    "heldout_real": "heldout_real_libri",
    "heldout_synth": "heldout_synth_cosyvoice",
}


def _oracle_speakers(voice_plan: dict[str, Any], enroll_mode: str = DEFAULT_ENROLL_MODE) -> list[SpeakerPlan]:
    if enroll_mode not in ENROLL_MODES:
        raise ValueError(f"unknown enroll_mode {enroll_mode!r}; expected one of {ENROLL_MODES}")
    assignments = list(voice_plan.get("assignments") or [])
    if not assignments:
        raise ValueError("oracle variant requires voice_plan.assignments")
    key = _ENROLL_KEY[enroll_mode]
    ref_kind = _ENROLL_REF_KIND[enroll_mode]
    speakers: list[SpeakerPlan] = []
    for i, assign in enumerate(assignments):
        if key not in assign:
            raise ValueError(
                f"assignment for SPK_{i} missing {key!r} (enroll_mode={enroll_mode}); "
                "run patch_enroll_paths.py first"
            )
        speakers.append(
            SpeakerPlan(
                speaker_id=f"SPK_{i}",
                ref_wav_path=Path(assign[key]),
                ref_kind=ref_kind,
                source_label=str(assign.get("voice_speaker_id", assign.get("speaker_id", f"SPK_{i}"))),
            )
        )
    return speakers


def _process_target_once(
    *,
    mixture: np.ndarray,
    speakers: list[SpeakerPlan],
    segments: list[Segment],
    dialog_wav: Path,
    out_dir: Path,
    dialog_id: str,
    source_set: str,
    anon_engine: str,
    cloned_anon_root: Path,
    wrapper: Any,
    temp_dir: Path,
    timeout_s: int,
    diarizer: Any,
    diar_rttm_path: Path | None,
    selection_run_id: str,
) -> AnonResult:
    """Target-speaker anonymization (arXiv 2510.09307).

    For EACH diarized speaker, anonymize only that speaker's segments and
    replace them (equal-power crossfade) into a copy of the original mixture,
    leaving every other speaker untouched. Writes one wav per target speaker:
    ``target_<SPK_id>.wav`` — in that file only that speaker is anonymized and
    all others keep their original voice. ``timing.json`` records the
    speaker_id -> filename and speaker_id -> diarization-label maps so the
    target of each file is identifiable.
    """
    n = mixture.shape[0]
    per_speaker_anon_seconds: dict[str, float] = {}
    per_speaker_selection_seeds: dict[str, str] = {}
    target_files: dict[str, str] = {}
    out_dir.mkdir(parents=True, exist_ok=True)

    for spk in speakers:
        label = spk.source_label or spk.speaker_id
        # Time-aligned masked-stream replacement (same method as diar_mask, which
        # preserves word timing): mask the mixture to this speaker's segments,
        # anonymize the FULL-LENGTH masked stream, then crossfade it back onto the
        # original via the smoothed mask. The old concat→anonymize→slice-by-ratio
        # path warped rhythm and flickered to the original voice mid-sentence.
        mask = build_speaker_mask(
            segments=segments, label=label, n_samples=n, sample_rate=SAMPLE_RATE,
        )
        if not np.any(mask > 0.5):
            continue
        # Bridge the diarizer's sub-second intra-turn gaps so the anonymized voice
        # doesn't drop back to the original mid-sentence — but never bridge a gap
        # another speaker talks through (they must stay untouched in this file).
        other_mask = np.zeros(n, dtype=np.float32)
        for other in speakers:
            if other.speaker_id == spk.speaker_id:
                continue
            other_mask = np.maximum(other_mask, build_speaker_mask(
                segments=segments, label=other.source_label or other.speaker_id,
                n_samples=n, sample_rate=SAMPLE_RATE))
        mask = _fill_mask_gaps(mask, other_mask, sample_rate=SAMPLE_RATE)

        masked = mask_audio(mixture, mask)
        if is_silent(masked):
            continue
        tmp_in = temp_dir / f"{spk.speaker_id}_{uuid.uuid4().hex}_extracted.wav"
        tmp_out = temp_dir / f"{spk.speaker_id}_{uuid.uuid4().hex}_anon.wav"
        sf.write(str(tmp_in), masked, SAMPLE_RATE, subtype="PCM_16")
        seed = _seed_for(dialog_id, "target", spk.speaker_id)
        per_speaker_selection_seeds[spk.speaker_id] = seed
        _call_wrapper(wrapper, engine=anon_engine, in_wav=tmp_in, out_wav=tmp_out,
                      cloned_anon_root=cloned_anon_root, seed=seed, timeout_s=timeout_s)
        anon_full = read_mono_wav(tmp_out, expected_sample_rate=SAMPLE_RATE)
        if anon_full.shape[0] > n:
            anon_full = anon_full[:n]
        elif anon_full.shape[0] < n:
            anon_full = np.pad(anon_full, (0, n - anon_full.shape[0]))

        # Composite: original everywhere, anonymized only in this speaker's
        # (gap-filled) regions, crossfaded by the smoothed mask. anon_full is
        # full-length so anonymized words sit exactly where the originals were.
        smask = _smooth_mask(mask, sample_rate=SAMPLE_RATE)
        final_audio = (mixture * (1.0 - smask) + anon_full * smask).astype(np.float32)

        scaled, _scale = deterministic_peak_scale(final_audio, ceiling_dbfs=PEAK_DBFS_CEILING)
        fname = f"target_{spk.speaker_id}.wav"
        _atomic_write_wav(out_dir / fname, scaled, SAMPLE_RATE)
        target_files[spk.speaker_id] = fname
        per_speaker_anon_seconds[spk.speaker_id] = float(np.sum(mask) / SAMPLE_RATE)

    if not target_files:
        raise ValueError("target variant produced no speaker outputs")

    diar_name = getattr(diarizer, "model_name", None) or type(diarizer).__name__
    timing = {
        "dialog_id": dialog_id,
        "source_set": source_set,
        "source_dialog_wav": str(dialog_wav),
        "anon_variant": "target",
        "anon_engine": anon_engine,
        "selection_run_id": selection_run_id,
        "sample_rate": SAMPLE_RATE,
        "n_speakers": len(speakers),
        "per_speaker_selection_seeds": per_speaker_selection_seeds,
        "per_speaker_anon_seconds": per_speaker_anon_seconds,
        "target_files": target_files,
        "speaker_label_map": {s.speaker_id: s.source_label for s in speakers},
        "tse_model": None,
        "tse_ref_kind": "diarization_masked_stream_replace",
        "diar_model": diar_name,
        "diar_pred_rttm_path": str(diar_rttm_path) if diar_rttm_path else None,
        "predicted_labels": [s.source_label for s in speakers],
        "code_revision": CODE_REVISION,
        "wesep_tse_version": "v1",
    }
    _atomic_write_json(out_dir / "timing.json", timing)
    if diar_rttm_path is not None:
        write_segments_rttm(diar_rttm_path, dialog_id, segments)

    return AnonResult(
        dialog_id=dialog_id,
        source_set=source_set,
        variant="target",
        sample_rate=SAMPLE_RATE,
        n_speakers=len(speakers),
        output_wav=out_dir / next(iter(target_files.values())),
        timing_json=out_dir / "timing.json",
        selection_run_id=selection_run_id,
        speakers=speakers,
    )


def _process_once(
    *,
    dialog_wav: Path,
    out_dir: Path,
    dialog_id: str,
    source_set: str,
    variant: str,
    anon_engine: str,
    cloned_anon_root: Path,
    voice_plan: dict[str, Any] | None,
    diarizer: Any | None,
    tse: Any,
    wrapper: Any,
    timeout_s: int,
    temp_root: Path,
    diar_cache_dir: Path | None = None,
    enroll_mode: str = DEFAULT_ENROLL_MODE,
) -> AnonResult:
    selection_run_id = str(uuid.uuid4())
    mixture = read_mono_wav(dialog_wav, expected_sample_rate=SAMPLE_RATE)
    prefix = f"anon-{os.getpid()}-{uuid.uuid4().hex}-"
    with tempfile.TemporaryDirectory(prefix=prefix, dir=str(temp_root)) as td:
        temp_dir = Path(td)
        segments: list[Segment] = []
        diar_rttm_path: Path | None = None
        if variant in ("diar_mask", "predicted", "target"):
            if diarizer is None:
                raise ValueError(f"{variant} variant requires a diarizer")
            speakers, segments, diar_rttm_path = _predicted_speakers(
                dialog_wav=dialog_wav,
                dialog_id=dialog_id,
                out_dir=out_dir,
                temp_dir=temp_dir,
                mixture=mixture,
                sample_rate=SAMPLE_RATE,
                diarizer=diarizer,
                diar_cache_dir=diar_cache_dir,
            )
        elif variant == "oracle":
            if voice_plan is None:
                raise ValueError("oracle variant requires voice_plan")
            speakers = _oracle_speakers(voice_plan, enroll_mode)
        else:
            raise ValueError(f"unknown anon variant: {variant!r}")

        if variant == "target":
            # Target-speaker anonymization writes one file PER speaker (only that
            # speaker anonymized, others original) — not a single remix. Handle it
            # separately and return before the remix path below.
            return _process_target_once(
                mixture=mixture,
                speakers=speakers,
                segments=segments,
                dialog_wav=dialog_wav,
                out_dir=out_dir,
                dialog_id=dialog_id,
                source_set=source_set,
                anon_engine=anon_engine,
                cloned_anon_root=cloned_anon_root,
                wrapper=wrapper,
                temp_dir=temp_dir,
                timeout_s=timeout_s,
                diarizer=diarizer,
                diar_rttm_path=diar_rttm_path,
                selection_run_id=selection_run_id,
            )

        anon_streams: list[np.ndarray] = []
        per_speaker_anon_seconds: dict[str, float] = {}
        per_speaker_selection_seeds: dict[str, str] = {}
        # For oracle: collect (extracted, anon_audio) pairs so we can apply
        # competitive masking across all speakers after the loop.
        oracle_pairs: list[tuple[np.ndarray, np.ndarray]] = []

        for spk in speakers:
            mask: np.ndarray | None = None
            if variant == "diar_mask":
                # Variant (a): mask the dialog to keep only this speaker's
                # predicted segments, silence elsewhere. Skip TSE entirely.
                mask = build_speaker_mask(
                    segments=segments,
                    label=spk.source_label or spk.speaker_id,
                    n_samples=mixture.shape[0],
                    sample_rate=SAMPLE_RATE,
                )
                extracted = mask_audio(mixture, mask)
                if is_silent(extracted):
                    # Speaker label with empty mask after edge-pad clipping —
                    # skip cleanly rather than feeding silence to cloned-anon.
                    continue
            else:
                ref_audio = read_mono_wav(spk.ref_wav_path, expected_sample_rate=SAMPLE_RATE)
                extracted = None
                for attempt in range(2):
                    extracted = _call_tse(tse, mixture, ref_audio, sample_rate=SAMPLE_RATE)
                    if not is_silent(extracted):
                        break
                    if attempt == 1:
                        raise SilentTSEFailure(
                            f"TSE output is silent for {spk.speaker_id} after retry"
                        )
                assert extracted is not None
            tmp_in = temp_dir / f"{spk.speaker_id}_{uuid.uuid4().hex}_extracted.wav"
            tmp_out = temp_dir / f"{spk.speaker_id}_{uuid.uuid4().hex}_anon.wav"
            sf.write(str(tmp_in), extracted, SAMPLE_RATE, subtype="PCM_16")
            seed = _seed_for(dialog_id, variant, spk.speaker_id)
            per_speaker_selection_seeds[spk.speaker_id] = seed
            _call_wrapper(
                wrapper,
                engine=anon_engine,
                in_wav=tmp_in,
                out_wav=tmp_out,
                cloned_anon_root=cloned_anon_root,
                seed=seed,
                timeout_s=timeout_s,
            )
            anon_audio = read_mono_wav(tmp_out, expected_sample_rate=SAMPLE_RATE)
            if anon_audio.shape[0] > mixture.shape[0]:
                anon_audio = anon_audio[: mixture.shape[0]]
            elif anon_audio.shape[0] < mixture.shape[0]:
                anon_audio = np.pad(anon_audio, (0, mixture.shape[0] - anon_audio.shape[0]))
            # For diar_mask: mask was already built above and applied here.
            # For predicted: TSE output covers the full dialog duration; the vocoder
            # hallucinates babble in regions where this speaker was silent. Re-apply
            # the diarization mask so each speaker's anonymous voice is heard only in
            # their own turns.
            if variant == "diar_mask" and mask is not None:
                anon_audio = (anon_audio * _smooth_mask(mask, sample_rate=SAMPLE_RATE)).astype(np.float32)
            elif variant == "predicted" and segments:
                pred_mask = build_speaker_mask(
                    segments=segments,
                    label=spk.source_label or spk.speaker_id,
                    n_samples=mixture.shape[0],
                    sample_rate=SAMPLE_RATE,
                )
                anon_audio = (anon_audio * _smooth_mask(pred_mask, sample_rate=SAMPLE_RATE)).astype(np.float32)
            elif variant == "oracle":
                # Collect for competitive masking below — don't append yet.
                oracle_pairs.append((extracted.astype(np.float32, copy=False),
                                     anon_audio.astype(np.float32, copy=False)))
                per_speaker_anon_seconds[spk.speaker_id] = float(anon_audio.shape[0] / SAMPLE_RATE)
                continue

            anon_streams.append(anon_audio.astype(np.float32, copy=False))
            per_speaker_anon_seconds[spk.speaker_id] = float(anon_audio.shape[0] / SAMPLE_RATE)

        # Oracle competitive masking: binary winner-take-all per sample.
        # Each sample is assigned to whichever speaker's TSE output has more energy.
        # A 200ms smoothing window on the binary mask prevents clicking at transitions.
        # This works even when TSE separation is poor (similar-sounding speakers):
        # the ratio mask (0→1) would give both speakers ~0.5 everywhere → interference,
        # while winner-take-all always assigns each moment to exactly one speaker.
        if oracle_pairs:
            _win = max(1, int(0.20 * SAMPLE_RATE))  # 200ms smoothing
            _smooth_energies = []
            for _ext, _ in oracle_pairs:
                _e = np.abs(_ext.astype(np.float32))
                _smooth_energies.append(np.convolve(_e, np.ones(_win) / _win, mode="same"))
            # Absolute silence gate: threshold = 3% of the max energy across all speakers.
            # When neither speaker clears this, the gap is silence — no vocoder noise.
            _global_max = max(e.max() for e in _smooth_energies) + 1e-8
            _silence_gate = (sum(_smooth_energies) > _global_max * 0.03).astype(np.float32)
            for _i, (_ext, _anon) in enumerate(oracle_pairs):
                # Binary winner-take-all: 1 where this speaker dominates
                _others_e = sum(e for j, e in enumerate(_smooth_energies) if j != _i) + 1e-8
                _binary = (_smooth_energies[_i] > _others_e).astype(np.float32)
                # Gate: zero out regions where nobody is speaking
                _final_mask = (_binary * _silence_gate).astype(np.float32)
                _masked = (_anon * _smooth_mask(_final_mask, sample_rate=SAMPLE_RATE)).astype(np.float32)
                anon_streams.append(_masked)
            # per_speaker_anon_seconds already set above in the loop

        remix = np.sum(np.stack(anon_streams, axis=0), axis=0).astype(np.float32)
        scaled, scale = deterministic_peak_scale(remix, ceiling_dbfs=PEAK_DBFS_CEILING)

        timing = {
            "dialog_id": dialog_id,
            "source_set": source_set,
            "source_dialog_wav": str(dialog_wav),
            "anon_variant": variant,
            "anon_engine": anon_engine,
            "selection_run_id": selection_run_id,
            "selection_seed": hashlib.md5(f"{dialog_id}::{variant}::{source_set}".encode()).hexdigest(),
            "per_speaker_selection_seeds": per_speaker_selection_seeds,
            "sample_rate": SAMPLE_RATE,
            "n_speakers": len(speakers),
            "tse_model": DEFAULT_TSE_MODEL,
            "tse_ref_kind": speakers[0].ref_kind if speakers else None,
            "per_speaker_durations_s": {
                s.speaker_id: (s.duration_s if s.duration_s is not None else float(mixture.shape[0] / SAMPLE_RATE))
                for s in speakers
            },
            "per_speaker_anon_seconds": per_speaker_anon_seconds,
            "final_peak_scale_applied": float(scale),
            "code_revision": CODE_REVISION,
            "wesep_tse_version": "v1",
        }
        if variant == "oracle":
            # Phase 7b: record which enrollment flavor produced this output so
            # output_valid can reject another mode's stale output.
            timing["enroll_mode"] = enroll_mode
            timing["tse_ref_kind"] = _ENROLL_REF_KIND[enroll_mode]
        if variant == "target":
            timing["tse_model"] = None
            timing["tse_ref_kind"] = "diarization_segment_concat"
        if variant in ("predicted", "target"):
            diar_name = getattr(diarizer, "model_name", None) or type(diarizer).__name__
            timing["diar_model"] = diar_name
            timing["diar_pred_rttm_path"] = str(diar_rttm_path)
            timing["predicted_labels"] = [s.source_label for s in speakers]

        out_dir.mkdir(parents=True, exist_ok=True)
        _atomic_write_wav(out_dir / "dialog.wav", scaled, SAMPLE_RATE)
        _atomic_write_json(out_dir / "timing.json", timing)
        if variant in ("predicted", "target") and diar_rttm_path is not None:
            write_segments_rttm(diar_rttm_path, dialog_id, segments)

    return AnonResult(
        dialog_id=dialog_id,
        source_set=source_set,
        variant=variant,
        sample_rate=SAMPLE_RATE,
        n_speakers=len(speakers),
        output_wav=out_dir / "dialog.wav",
        timing_json=out_dir / "timing.json",
        selection_run_id=selection_run_id,
        speakers=speakers,
    )


def process_dialog(
    *,
    dialog_wav: Path | str,
    out_dir: Path | str,
    dialog_id: str,
    source_set: str,
    variant: str,
    cloned_anon_root: Path | str,
    anon_engine: str = ANON_ENGINE,
    voice_plan: dict[str, Any] | None = None,
    diarizer: Any | None = None,
    tse: Any,
    wrapper: Any | None = None,
    timeout_s: int = 1800,
    temp_root: Path | str | None = None,
    diar_cache_dir: Path | str | None = None,
    enroll_mode: str = DEFAULT_ENROLL_MODE,
    force: bool = False,
) -> AnonResult | None:
    """Process one dialog with retry and failure-sentinel policy.

    Returns:
        AnonResult with `status` set:
          - AnonStatus.RENDERED — successfully wrote dialog.wav + timing.json
          - AnonStatus.SKIPPED_RESUME — outputs already valid, nothing to do
          - AnonStatus.FAILED — exhausted retries; `.failed.json` sentinel
            was written

    distinct status values let the runner
    count rendered / skipped / failed correctly. Previously both skip and
    failure returned None, so failures masqueraded as skips and the
    runner could exit 0 with broken outputs.
    """
    out = Path(out_dir)
    sentinel = out.parent / f"{out.name}.failed.json"
    valid_enroll = enroll_mode if variant == "oracle" else None
    if not force and output_valid(
        out, variant=variant, source_set=source_set, anon_engine=anon_engine, enroll_mode=valid_enroll
    ):
        # clear stale failure sentinel when a previous
        # failed dialog is now valid (e.g. after a re-run with --force).
        _clear_failure_sentinel(sentinel)
        return AnonResult(
            dialog_id=dialog_id,
            source_set=source_set,
            variant=variant,
            sample_rate=SAMPLE_RATE,
            n_speakers=0,
            output_wav=out / "dialog.wav",
            timing_json=out / "timing.json",
            selection_run_id="",
            status=AnonStatus.SKIPPED_RESUME,
        )
    root = Path(temp_root) if temp_root is not None else Path(tempfile.gettempdir())
    root.mkdir(parents=True, exist_ok=True)
    client: Any = wrapper if wrapper is not None else run_anon
    last_exc: Exception | None = None
    last_tb = ""
    for _attempt in range(2):
        try:
            result = _process_once(
                dialog_wav=Path(dialog_wav),
                out_dir=out,
                dialog_id=dialog_id,
                source_set=source_set,
                variant=variant,
                anon_engine=anon_engine,
                cloned_anon_root=Path(cloned_anon_root),
                voice_plan=voice_plan,
                diarizer=diarizer,
                tse=tse,
                wrapper=client,
                timeout_s=timeout_s,
                temp_root=root,
                diar_cache_dir=Path(diar_cache_dir) if diar_cache_dir is not None else None,
                enroll_mode=enroll_mode,
            )
            # clear stale .failed.json on success.
            _clear_failure_sentinel(sentinel)
            return result
        except SilentTSEFailure as e:
            # silent TSE is deterministic; don't outer-retry.
            last_exc = e
            last_tb = traceback.format_exc()
            _remove_dialog_artifacts(out)
            break
        except Exception as e:
            last_exc = e
            last_tb = traceback.format_exc()
            _remove_dialog_artifacts(out)
    assert last_exc is not None
    _remove_dialog_artifacts(out)
    _write_failure(out, dialog_id, last_exc, last_tb)
    return AnonResult(
        dialog_id=dialog_id,
        source_set=source_set,
        variant=variant,
        sample_rate=SAMPLE_RATE,
        n_speakers=0,
        output_wav=out / "dialog.wav",
        timing_json=out / "timing.json",
        selection_run_id="",
        status=AnonStatus.FAILED,
    )


def _clear_failure_sentinel(sentinel: Path) -> None:
    """Remove a stale `.failed.json` so verify_anon doesn't count old failures."""
    try:
        sentinel.unlink()
    except FileNotFoundError:
        pass


def anon_output_dir(
    output_root: Path,
    variant: str,
    source_rel_dir: Path,
    dialog_id: str,
    engine: str | None = None,
    enroll_mode: str | None = None,
) -> Path:
    # Separate folders per (variant, enroll_mode, engine) so outputs never mix:
    #   diar_mask_selection/, predicted_ohnn/,
    #   oracle_heldout_real_selection/, oracle_heldout_synth_selection/,
    #   oracle_selfmatch_selection/.
    base = variant
    if variant == "oracle" and enroll_mode:
        base = f"{variant}_{enroll_mode}"
    top = f"{base}_{engine}" if engine else base
    return output_root / top / source_rel_dir / _safe_dialog_name(dialog_id)
