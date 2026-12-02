"""Speaker-verification embeddings + EER + FAR @ EER.

Rev 4 wraps the legacy MSA + VPC-ASV stack at `src/medical_bench/eval_legacy/`
instead of re-implementing. Two ASV backends:
  * `ecapa_ssl` (PRIMARY, user-locked) — VPC 2026 reference: WavLM-Large +
    custom ECAPA-TDNN. Weights at `data/.cache/asv_ssl/`.
  * `ecapa` (BASELINE) — `speechbrain/spkrec-ecapa-voxceleb`.

EER + FAR are computed via the canonical DET-curve method (legacy
`asv.compute_em.compute_det_curve` / `compute_eer`), not the naive
threshold search we had in rev 3.
"""

from __future__ import annotations

import json
import math
import os
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from medical_bench.eval import canonical_row
from medical_bench.eval.pairs import EmbeddingRecord, duration_bin, sample_eer_pairs

ECAPA_MODEL_ID = "speechbrain/spkrec-ecapa-voxceleb"
ECAPA_EXPECTED_SR = 16_000   # ECAPA-TDNN was trained at 16 kHz; we resample if input differs.

# ASV backend selector (rev 4). Default to ecapa_ssl per user lock; override
# via env for the cheap baseline + for unit tests.
ASV_BACKEND = os.environ.get("EVAL_ASV_BACKEND", "ecapa_ssl")
VPC_ASV_MODEL_DIR = os.environ.get(
    "EVAL_VPC_ASV_MODEL_DIR",
    str(Path(__file__).resolve().parents[3] / "data" / ".cache" / "asv_ssl"),
)


@dataclass(frozen=True)
class RTTMSegment:
    dialog_id: str
    speaker_id: str
    start_s: float
    duration_s: float


def parse_rttm(path: Path | str) -> list[RTTMSegment]:
    rows: list[RTTMSegment] = []
    with Path(path).open() as f:
        for line in f:
            if not line.strip():
                continue
            parts = line.split()
            if len(parts) < 8 or parts[0] != "SPEAKER":
                raise ValueError(f"invalid RTTM line in {path}: {line.rstrip()}")
            rows.append(
                RTTMSegment(
                    dialog_id=parts[1],
                    start_s=float(parts[3]),
                    duration_s=float(parts[4]),
                    speaker_id=parts[7],
                )
            )
    return rows


def _resample_to_16k(audio: np.ndarray, sample_rate: int) -> np.ndarray:
    if sample_rate == ECAPA_EXPECTED_SR:
        return np.asarray(audio, dtype=np.float32)
    try:
        import resampy

        return resampy.resample(
            np.asarray(audio, dtype=np.float32),
            int(sample_rate),
            ECAPA_EXPECTED_SR,
        )
    except ImportError:
        from scipy.signal import resample_poly
        from math import gcd

        g = gcd(int(sample_rate), ECAPA_EXPECTED_SR)
        return resample_poly(
            np.asarray(audio, dtype=np.float32),
            ECAPA_EXPECTED_SR // g,
            int(sample_rate) // g,
        )


class ECAPAEmbedder:
    """Lazy wrapper around the user-selected ASV backend.

    Backends (selected via `EVAL_ASV_BACKEND`):
      * `ecapa_ssl` (default) — VPC 2026 reference (WavLM-Large + custom
        ECAPA-TDNN) via `eval_legacy.vpc_asv.speechbrain_vectors`. Requires
        model weights at `EVAL_VPC_ASV_MODEL_DIR` (default
        `data/.cache/asv_ssl/`).
      * `ecapa` — `speechbrain/spkrec-ecapa-voxceleb` baseline.
    """

    def __init__(
        self,
        backend: str | None = None,
        model_id: str = ECAPA_MODEL_ID,
        model_dir: str | None = None,
        device: str | None = None,
    ) -> None:
        self.backend = backend or ASV_BACKEND
        self.device = device
        if self.backend == "ecapa_ssl":
            # Lazy import — pulls in WavLM + custom ECAPA stack from
            # eval_legacy. Only imported when the user actually requests
            # the VPC backend so tests that mock the ASV don't pay this cost.
            from medical_bench.eval_legacy.vpc_asv.speechbrain_vectors import (
                SpeechBrainVectors,
            )

            self.classifier = SpeechBrainVectors(
                model_path=Path(model_dir or VPC_ASV_MODEL_DIR),
                vec_type="ecapa_ssl",
                device=device or "cpu",
            )
        elif self.backend == "ecapa":
            from speechbrain.inference.speaker import EncoderClassifier

            # If model_dir is provided, load from that prepared local dir and
            # set savedir to the same path so speechbrain doesn't try to
            # download a copy (matters on hosts that can't reach HF, like the
            # cloud-internal GPU box).
            src = model_dir or model_id
            kwargs: dict[str, Any] = {"source": src}
            if device:
                kwargs["run_opts"] = {"device": device}
            if model_dir:
                kwargs["savedir"] = model_dir
            self.classifier = EncoderClassifier.from_hparams(**kwargs)
        else:
            raise ValueError(
                f"unknown EVAL_ASV_BACKEND={self.backend!r} "
                f"(expected 'ecapa_ssl' or 'ecapa')"
            )

    def embed(self, audio: np.ndarray, sample_rate: int) -> np.ndarray:
        audio = _resample_to_16k(audio, sample_rate).astype(np.float32, copy=False)
        # WavLM-Large + ECAPA-TDNN conv stack crashes when the input fed into
        # fbank is too short (seen as `padding (2,2) at dim [1, 80, 1]`). The
        # VPC extract_vector internally runs np.trim_zeros() on its input,
        # which can shrink mostly-silent clips back to ~1 frame even after we
        # length-pad. Mimic that trim ourselves first, then tile to >=1s. For
        # fully-silent speakers, fall back to a constant non-zero clip so the
        # script's trim_zeros can't re-empty it and crash the conv stack.
        MIN_SAMPLES = ECAPA_EXPECTED_SR  # 1 second
        if audio.shape[0] > 0:
            audio = np.trim_zeros(audio)
        if audio.shape[0] < MIN_SAMPLES:
            if audio.shape[0] == 0:
                audio = np.full(MIN_SAMPLES, 1e-3, dtype=np.float32)
            else:
                reps = (MIN_SAMPLES + audio.shape[0] - 1) // audio.shape[0]
                audio = np.tile(audio, reps)[:MIN_SAMPLES].astype(np.float32, copy=False)
        import torch

        wav_1d = torch.as_tensor(audio, dtype=torch.float32)  # (T,)
        with torch.no_grad():
            if self.backend == "ecapa_ssl":
                # SpeechBrainVectors.extract_vector wraps np.trim_zeros() on the
                # input audio's .cpu().numpy() — that only works on 1-D arrays.
                # The VPC script itself re-adds the batch dim inside. Pass 1-D.
                # It also calls self.wavlm_.extract_features([wav_path]) which
                # needs a real file path, so we write a temp WAV at 16 kHz.
                import tempfile
                import soundfile as sf  # local import (lazy)

                with tempfile.NamedTemporaryFile(
                    suffix=".wav", delete=True
                ) as tmp:
                    sf.write(tmp.name, audio, ECAPA_EXPECTED_SR, subtype="PCM_16")
                    emb = self.classifier.extract_vector(
                        wav_1d, ECAPA_EXPECTED_SR, wav_path=tmp.name,
                    )
            else:
                emb = self.classifier.encode_batch(wav_1d.unsqueeze(0))
        arr = emb.detach().cpu().numpy().reshape(-1)
        return arr.astype(np.float32, copy=False)


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom <= 0:
        return 0.0
    return float(np.dot(a, b) / denom)


def equal_error_rate_and_far(
    positive_scores: list[float],
    negative_scores: list[float],
) -> tuple[float, float, float]:
    """Compute EER + FAR @ EER threshold via the legacy DET-curve method.

    Rev 4: delegates to `eval_legacy.asv.compute_em.compute_eer` (the
    canonical MSA reference) instead of our rev-3 linear threshold search.
    Returns (eer, threshold_at_eer, far_at_threshold). FAR is a separate
    privacy-meaningful metric (linkability of orig→anon at the EER cut).
    """
    if not positive_scores or not negative_scores:
        return float("nan"), float("nan"), float("nan")
    # Use the pure-numpy extraction of the legacy MSA DET-curve math.
    # The full `eval_legacy/asv/compute_em.py` eagerly loads torch +
    # speechbrain + downloads weights at import — we don't want that
    # in unit tests or for the math-only path.
    from medical_bench.eval._eer_math import compute_eer as _compute_eer
    from medical_bench.eval._eer_math import compute_far as _compute_far

    target = np.asarray(positive_scores, dtype=float)
    nontarget = np.asarray(negative_scores, dtype=float)
    eer, threshold = _compute_eer(target, nontarget)
    far = _compute_far(nontarget, threshold)
    return float(eer), float(threshold), float(far)


def equal_error_rate(positive_scores: list[float], negative_scores: list[float]) -> float:
    """Compute EER from same-speaker and different-speaker similarity scores."""
    if not positive_scores or not negative_scores:
        return float("nan")
    scores = sorted(set(positive_scores + negative_scores))
    if len(scores) == 1:
        return 0.5
    thresholds = [scores[0] - 1e-9] + scores + [scores[-1] + 1e-9]
    best = (float("inf"), 1.0)
    p = len(positive_scores)
    n = len(negative_scores)
    for threshold in thresholds:
        fnr = sum(score < threshold for score in positive_scores) / p
        fpr = sum(score >= threshold for score in negative_scores) / n
        gap = abs(fnr - fpr)
        eer = (fnr + fpr) / 2.0
        if gap < best[0]:
            best = (gap, eer)
    return float(best[1])


def _speaker_meta_from_timing(timing: dict[str, Any]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for turn in timing.get("turns", []):
        sid = str(turn.get("speaker_id", ""))
        out[sid] = {
            "voice_speaker_id": str(turn.get("voice_speaker_id", sid)),
            "role": str(turn.get("speaker_role", turn.get("role", ""))),
        }
    return out


def _speaker_meta_from_voice_plan(voice_plan: dict[str, Any] | None) -> dict[str, dict[str, Any]]:
    """Build the speaker_id→{voice_speaker_id, role} map from a Phase-2 voice plan.

    Phase 7 timing.json doesn't carry
    per-turn voice_speaker_id, so the timing-based extractor falls back to
    a constant SPK_0 that conflates unrelated dialogs as same-speaker pairs.
    Voice plans (voice_assignments.jsonl) are the authoritative source.
    """
    out: dict[str, dict[str, Any]] = {}
    if not voice_plan:
        return out
    for assign in voice_plan.get("assignments", []):
        sid = str(assign.get("speaker_id", ""))
        out[sid] = {
            "voice_speaker_id": str(assign.get("voice_speaker_id", sid)),
            "role": str(assign.get("speaker_role", "")),
        }
    return out


def mean_pool_speaker_embeddings(
    *,
    wav_path: Path,
    rttm_path: Path,
    timing_path: Path | None,
    embedder: Any,
    voice_plan: dict[str, Any] | None = None,
) -> list[tuple[str, str, str, np.ndarray, float]]:
    """Extract final-bucket speaker embeddings from RTTM regions.

    `voice_plan` (from voice_assignments.jsonl) is the authoritative
    speaker_id→voice_speaker_id mapping when timing.json doesn't carry
    turn-level metadata (Phase 7 outputs).
    """
    audio, sr = sf.read(str(wav_path), dtype="float32", always_2d=False)
    if getattr(audio, "ndim", 1) == 2:
        audio = audio[:, 0]
    timing = json.loads(timing_path.read_text()) if timing_path and timing_path.is_file() else {}
    meta = _speaker_meta_from_timing(timing)
    if voice_plan:
        # timing fallback at line above writes
        # `voice_speaker_id=speaker_id` (a placeholder) when timing has no
        # real value — for Phase 7 outputs this is EVERY turn. setdefault
        # would no-op against the placeholder, so the row is silently
        # rejected later. We OVERRIDE placeholder entries from the voice plan.
        plan_meta = _speaker_meta_from_voice_plan(voice_plan)
        for k, v in plan_meta.items():
            existing = meta.get(k)
            if (
                existing is None
                or existing.get("voice_speaker_id", k) == k  # placeholder
            ):
                meta[k] = v

    per_speaker: dict[str, list[np.ndarray]] = defaultdict(list)
    duration_s: dict[str, float] = defaultdict(float)
    for seg in parse_rttm(rttm_path):
        start = max(0, int(round(seg.start_s * sr)))
        end = min(len(audio), int(round((seg.start_s + seg.duration_s) * sr)))
        if end <= start:
            continue
        per_speaker[seg.speaker_id].append(embedder.embed(audio[start:end], sr))
        duration_s[seg.speaker_id] += (end - start) / sr

    rows: list[tuple[str, str, str, np.ndarray, float]] = []
    for speaker_id, embeddings in sorted(per_speaker.items()):
        pooled = np.mean(np.vstack(embeddings), axis=0)
        m = meta.get(speaker_id, {})
        voice_id = m.get("voice_speaker_id", "")
        # without a real voice_speaker_id, the
        # downstream pair sampler would treat e.g. SPK_0 in two unrelated
        # dialogs as the same speaker. We refuse to emit such rows.
        if not voice_id or voice_id == speaker_id:
            continue
        rows.append(
            (
                speaker_id,
                str(voice_id),
                str(m.get("role", "")),
                pooled.astype(np.float32, copy=False),
                duration_s[speaker_id],
            )
        )
    return rows


def score_pairs(positives: list[tuple[EmbeddingRecord, EmbeddingRecord]], negatives: list[tuple[EmbeddingRecord, EmbeddingRecord]]) -> tuple[list[float], list[float]]:
    pos_scores = [cosine_similarity(np.asarray(a.embedding), np.asarray(b.embedding)) for a, b in positives]
    neg_scores = [cosine_similarity(np.asarray(a.embedding), np.asarray(b.embedding)) for a, b in negatives]
    return pos_scores, neg_scores


def compute_bucket_eer(
    records: list[EmbeddingRecord],
    *,
    seed: int,
    n_positive: int = 5000,
    n_negative: int = 5000,
) -> dict[str, Any]:
    positives, negatives = sample_eer_pairs(
        records,
        n_positive=n_positive,
        n_negative=n_negative,
        seed=seed,
    )
    pos_scores, neg_scores = score_pairs(positives, negatives)
    # Rev 4: canonical DET-curve EER + FAR @ EER threshold via the legacy
    # MSA reference. FAR is the linkability metric — measures how often
    # anonymized samples are mistakenly accepted as the original speaker
    # at the EER decision boundary.
    eer, threshold, far = equal_error_rate_and_far(pos_scores, neg_scores)
    return {
        "eer": eer,
        "far_at_eer": far,
        "threshold_at_eer": threshold,
        "n_positive": len(pos_scores),
        "n_negative": len(neg_scores),
        "positive_scores": pos_scores,
        "negative_scores": neg_scores,
    }


def build_eer_rows(
    records: list[EmbeddingRecord],
    *,
    seeds: list[int] | tuple[int, ...] = (0, 1, 2),
    anon_method: str = "",
) -> list[dict[str, object]]:
    by_bucket: dict[tuple[str, str, str, str, str], list[EmbeddingRecord]] = defaultdict(list)
    for rec in records:
        by_bucket[rec.bucket_key].append(rec)

    rows: list[dict[str, object]] = []
    for bucket, group in sorted(by_bucket.items()):
        split, source_set, overlap, snr, variant = bucket
        eer_values: list[float] = []
        far_values: list[float] = []
        for seed in seeds:
            result = compute_bucket_eer(group, seed=seed)
            eer_metric = result["eer"]
            far_metric = result["far_at_eer"]
            if isinstance(eer_metric, float) and not math.isnan(eer_metric):
                eer_values.append(eer_metric)
            if isinstance(far_metric, float) and not math.isnan(far_metric):
                far_values.append(far_metric)
            base_extra = {
                "n_positive": result["n_positive"],
                "n_negative": result["n_negative"],
                "threshold_at_eer": result["threshold_at_eer"],
            }
            # emit BOTH eer + far_at_eer per seed
            # (per-bucket linkability metric is required by rev-4 plan §2.1).
            rows.append(
                canonical_row(
                    dialog_id="",
                    split=split,
                    source_set=source_set,
                    overlap=overlap,
                    snr=snr,
                    variant=variant,
                    anon_method=anon_method,
                    metric_name="eer",
                    metric_value=eer_metric,
                    n_items=result["n_positive"] + result["n_negative"],
                    seed=seed,
                    source_transcript_kind="ground_truth",
                    extra_json=json.dumps(base_extra, sort_keys=True),
                )
            )
            rows.append(
                canonical_row(
                    dialog_id="",
                    split=split,
                    source_set=source_set,
                    overlap=overlap,
                    snr=snr,
                    variant=variant,
                    anon_method=anon_method,
                    metric_name="far_at_eer",
                    metric_value=far_metric,
                    n_items=result["n_positive"] + result["n_negative"],
                    seed=seed,
                    source_transcript_kind="ground_truth",
                    extra_json=json.dumps(base_extra, sort_keys=True),
                )
            )
        if eer_values:
            rows.append(
                canonical_row(
                    split=split,
                    source_set=source_set,
                    overlap=overlap,
                    snr=snr,
                    variant=variant,
                    anon_method=anon_method,
                    metric_name="eer_std",
                    metric_value=float(np.std(eer_values)),
                    n_items=len(eer_values),
                    seed=",".join(str(s) for s in seeds),
                    source_transcript_kind="ground_truth",
                )
            )
        if far_values:
            rows.append(
                canonical_row(
                    split=split,
                    source_set=source_set,
                    overlap=overlap,
                    snr=snr,
                    variant=variant,
                    anon_method=anon_method,
                    metric_name="far_at_eer_std",
                    metric_value=float(np.std(far_values)),
                    n_items=len(far_values),
                    seed=",".join(str(s) for s in seeds),
                    source_transcript_kind="ground_truth",
                )
            )
    return rows


def embedding_record_from_parts(
    *,
    dialog_id: str,
    split: str,
    source_set: str,
    overlap: str,
    snr: str,
    variant: str,
    voice_speaker_id: str,
    role: str,
    active_duration_s: float,
    embedding: np.ndarray,
) -> EmbeddingRecord:
    return EmbeddingRecord(
        dialog_id=dialog_id,
        voice_speaker_id=voice_speaker_id,
        split=split,
        source_set=source_set,
        overlap=overlap,
        snr=snr,
        variant=variant,
        role=role,
        duration_bin=duration_bin(active_duration_s),
        embedding=embedding,
    )

