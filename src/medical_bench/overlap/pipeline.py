"""End-to-end Set B rendering for one dialog at one target ratio.

Inputs (per dialog):
  * Set A manifest at `data/processed/set_a/{dialog_dir}/manifest.json`
  * Per-turn WAVs at `manifest['turns'][i]['wav_path']`

Outputs (per dialog × ratio, written under
`data/processed/set_b/overlap_{NN}/{dialog_dir}/`):
  * `dialog.wav` — mono float32 mixed dialog @ source sample rate
  * `dialog.rttm` — DIHARD III ground truth
  * `timing.json` — sample-accurate truth + audit metadata

Driven by `scripts/build_set_b.py` for the full corpus run; reused directly
in unit tests with synthetic 3-turn fixtures.
"""

from __future__ import annotations

import json
import logging
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from medical_bench.overlap.mixer import (
    PEAK_DBFS_CEILING,
    TARGET_LUFS,
    deterministic_peak_scale,
    lufs_normalize,
    measure_integrated_lufs,
    read_turn_wav,
    write_wav_atomic,
)
from medical_bench.overlap.ratio import parse_target_ratio
from medical_bench.overlap.rttm import RTTMRow, write_rttm
from medical_bench.overlap.scheduler import (
    DEFAULT_N_MAX,
    ScheduleResult,
    TurnSpec,
    schedule_dialog,
)

logger = logging.getLogger(__name__)


# Tag stored in `timing.json.code_revision` (used by verify_set_b for audit).
CODE_REVISION = "phase4-rev8"


def _finite_or_none(x: float) -> float | None:
    """Map non-finite floats to None for JSON safety.

    `json.dumps` happily writes `Infinity` / `NaN` (which aren't valid JSON),
    so we normalize at the boundary and pair this with `allow_nan=False`.
    """
    return float(x) if math.isfinite(x) else None


@dataclass(frozen=True)
class TurnInput:
    """One Set A turn ready to be scheduled + mixed.

    `wav_path` is absolute. `duration_samples` comes from the actual WAV
    read at pipeline time (not the manifest's `duration_s`) — plan §11
    failure mode #8 says the WAV is authoritative when they disagree.
    """

    index: int
    speaker_id: str
    voice_speaker_id: str
    wav_path: Path
    audio: np.ndarray  # mono float32, post-LUFS-normalize
    duration_samples: int

    def to_spec(self) -> TurnSpec:
        return TurnSpec(
            index=self.index,
            speaker_id=self.speaker_id,
            duration_samples=self.duration_samples,
        )


@dataclass
class PipelineResult:
    """In-memory render result. Caller decides whether to persist (`write_*`)."""

    dialog_id: str
    sample_rate: int
    target_ratio: float
    schedule: ScheduleResult
    mix: np.ndarray = field(repr=False)
    final_mix_lufs: float
    final_peak_scale: float
    per_turn_lufs_measured: list[float] = field(default_factory=list)
    per_turn_lufs_applied: list[bool] = field(default_factory=list)
    turn_inputs: list[TurnInput] = field(default_factory=list, repr=False)


def load_turn_inputs(
    manifest: dict[str, Any],
    *,
    repo_root: Path,
    expected_sample_rate: int,
) -> tuple[list[TurnInput], list[float], list[bool]]:
    """Load per-turn WAVs and LUFS-normalize them.

    Returns (`turn_inputs`, `measured_lufs_per_turn`, `applied_per_turn`).

    Raises `ValueError` on sample-rate mismatch (plan §11 failure mode #6).
    """
    inputs: list[TurnInput] = []
    measured: list[float] = []
    applied: list[bool] = []
    for t in manifest["turns"]:
        wav_path = (repo_root / t["wav_path"]).resolve()
        if not wav_path.is_file():
            raise FileNotFoundError(f"missing turn WAV: {wav_path}")
        audio = read_turn_wav(wav_path, expected_sample_rate=expected_sample_rate)
        norm_audio, outcome = lufs_normalize(audio, expected_sample_rate)
        measured.append(outcome.measured_lufs)
        applied.append(outcome.applied)
        inputs.append(
            TurnInput(
                index=int(t["index"]),
                speaker_id=str(t["speaker_id"]),
                voice_speaker_id=str(t["voice_speaker_id"]),
                wav_path=wav_path,
                audio=norm_audio,
                duration_samples=norm_audio.shape[0],
            )
        )
    return inputs, measured, applied


def render_one_dialog(
    manifest: dict[str, Any],
    *,
    target_ratio: float,
    repo_root: Path,
    sample_rate: int | None = None,
    n_max: int = DEFAULT_N_MAX,
) -> PipelineResult:
    """Render one dialog at one target ratio. No disk I/O for outputs.

    `sample_rate` defaults to the manifest's value. Caller is responsible
    for writing `mix` + `timing.json` + `dialog.rttm` to disk via
    `write_pipeline_outputs`.
    """
    target = parse_target_ratio(target_ratio)
    dialog_id = manifest["dialog_id"]
    manifest_sr = int(manifest["sample_rate"])
    if sample_rate is not None and sample_rate != manifest_sr:
        # Caller-provided SR must match the manifest — otherwise it's a
        # foot-gun where the override silently shadows the WAV-vs-manifest
        # check.
        raise ValueError(
            f"sample_rate override ({sample_rate}) disagrees with manifest "
            f"sample_rate ({manifest_sr}) for dialog {dialog_id!r}"
        )
    sr = manifest_sr

    inputs, lufs_measured, lufs_applied = load_turn_inputs(
        manifest, repo_root=repo_root, expected_sample_rate=sr
    )

    schedule = schedule_dialog(
        [t.to_spec() for t in inputs],
        dialog_id=dialog_id,
        target_ratio=target,
        sample_rate=sr,
        n_max=n_max,
    )

    if not schedule.scheduled_turns:
        # Empty dialog — emit a zero-sample mix and bail cleanly.
        empty = np.zeros(0, dtype=np.float32)
        return PipelineResult(
            dialog_id=dialog_id,
            sample_rate=sr,
            target_ratio=target,
            schedule=schedule,
            mix=empty,
            final_mix_lufs=float("-inf"),
            final_peak_scale=1.0,
            per_turn_lufs_measured=lufs_measured,
            per_turn_lufs_applied=lufs_applied,
            turn_inputs=inputs,
        )

    total_samples = max(s.end_sample for s in schedule.scheduled_turns)
    # Local render_mix import avoided: build placements then call mixer.
    from medical_bench.overlap.mixer import render_mix

    by_index = {t.index: t for t in inputs}
    placements: list[tuple[int, int, np.ndarray]] = []
    for s in schedule.scheduled_turns:
        ti = by_index[s.index]
        placements.append((s.start_sample, s.end_sample, ti.audio))

    mix = render_mix(placements, total_samples=total_samples)
    scaled, scale = deterministic_peak_scale(mix, ceiling_dbfs=PEAK_DBFS_CEILING)
    final_lufs = measure_integrated_lufs(scaled, sr)

    return PipelineResult(
        dialog_id=dialog_id,
        sample_rate=sr,
        target_ratio=target,
        schedule=schedule,
        mix=scaled,
        final_mix_lufs=final_lufs,
        final_peak_scale=scale,
        per_turn_lufs_measured=lufs_measured,
        per_turn_lufs_applied=lufs_applied,
        turn_inputs=inputs,
    )


def build_timing_json(result: PipelineResult) -> dict[str, Any]:
    """Construct the `timing.json` payload (plan §2 schema)."""
    sched = result.schedule
    by_input = {t.index: t for t in result.turn_inputs}

    turns_payload: list[dict[str, Any]] = []
    for s in sched.scheduled_turns:
        ti = by_input[s.index]
        # wav_path relative to repo root if possible, else absolute.
        wav_path_str = str(ti.wav_path)
        turns_payload.append(
            {
                "index": s.index,
                "speaker_id": s.speaker_id,
                "voice_speaker_id": ti.voice_speaker_id,
                "start_sample": int(s.start_sample),
                "end_sample": int(s.end_sample),
                "duration_samples": int(s.duration_samples),
                "wav_path": wav_path_str,
            }
        )

    return {
        "dialog_id": result.dialog_id,
        "sample_rate": result.sample_rate,
        "target_overlap_ratio": float(result.target_ratio),
        "achievable_overlap_ratio": float(sched.achievable_ratio),
        "actual_overlap_ratio": float(sched.actual_ratio),
        "total_speech_samples": int(sched.total_speech_samples_value),
        "overlapped_speech_samples": int(sched.overlapped_samples),
        "target_overlap_samples": int(sched.target_overlap_samples),
        "allocated_overlap_samples": int(sched.allocated_overlap_samples),
        "lufs_per_turn_target": TARGET_LUFS,
        "final_mix_lufs": _finite_or_none(result.final_mix_lufs),
        "final_peak_dbfs_ceiling": PEAK_DBFS_CEILING,
        "final_peak_scale_applied": _finite_or_none(result.final_peak_scale),
        "per_speaker_snr_db": 0.0,
        "n_max_concurrent_speakers": sched.n_max_concurrent_speakers,
        "n_max_backoff_pairs": list(sched.n_max_backoff_pairs),
        "per_turn_lufs_measured": [
            _finite_or_none(l) for l in result.per_turn_lufs_measured
        ],
        "lufs_skipped_count": int(sum(1 for a in result.per_turn_lufs_applied if not a)),
        "lufs_applied_count": int(sum(1 for a in result.per_turn_lufs_applied if a)),
        "per_turn_lufs_applied": list(result.per_turn_lufs_applied),
        "code_revision": CODE_REVISION,
        "turns": turns_payload,
    }


def build_rttm_rows(result: PipelineResult) -> list[RTTMRow]:
    sched = result.schedule
    return [
        RTTMRow(
            dialog_id=result.dialog_id,
            speaker_id=s.speaker_id,
            start_sample=s.start_sample,
            end_sample=s.end_sample,
            sample_rate=result.sample_rate,
        )
        for s in sched.scheduled_turns
    ]


def write_pipeline_outputs(
    result: PipelineResult,
    *,
    out_dir: Path,
) -> dict[str, Path]:
    """Persist `dialog.wav`, `dialog.rttm`, `timing.json` to `out_dir`.

    Each write is atomic (.partial → rename). Returns the dict of written
    paths.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    wav_path = out_dir / "dialog.wav"
    rttm_path = out_dir / "dialog.rttm"
    timing_path = out_dir / "timing.json"

    write_wav_atomic(wav_path, result.mix, result.sample_rate, subtype="PCM_16")
    write_rttm(rttm_path, build_rttm_rows(result))

    payload = build_timing_json(result)
    tmp = timing_path.with_suffix(".json.partial")
    # allow_nan=False makes any leftover NaN/Inf crash here (loudly) rather
    # than producing non-standard JSON that downstream tools choke on.
    tmp.write_text(json.dumps(payload, indent=2, allow_nan=False))
    tmp.replace(timing_path)
    return {"dialog_wav": wav_path, "dialog_rttm": rttm_path, "timing_json": timing_path}


def set_b_dialog_dir(
    *,
    set_b_root: Path,
    target_ratio: float,
    dialog_id: str,
) -> Path:
    """Compute output directory for one (dialog, ratio) combo.

    Follows the plan §2 layout: `set_b/overlap_NN/{dialog_id_with_double_colon_replaced}/`.

    Validates the ratio through `parse_target_ratio` so a non-canonical
    value never silently creates an off-grid directory like
    `overlap_08` for 0.075.
    """
    canonical = parse_target_ratio(target_ratio)
    pct = int(round(canonical * 100))
    ratio_dir = f"overlap_{pct:02d}"
    safe_dialog = dialog_id.replace("::", "__")
    return set_b_root / ratio_dir / safe_dialog


def output_already_exists(out_dir: Path) -> bool:
    """Skip-condition for resume-on-failure (plan §11 failure mode #7).

    All three output artifacts must exist for the dialog to be considered
    done. A partial directory (e.g., just `dialog.wav`) re-renders.
    """
    return (
        (out_dir / "dialog.wav").is_file()
        and (out_dir / "dialog.rttm").is_file()
        and (out_dir / "timing.json").is_file()
    )
