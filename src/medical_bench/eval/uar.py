"""AVD emotion prediction and UAR computation."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from medical_bench.eval import canonical_row
from medical_bench.eval.uar_calibration import AVDLogisticCalibrator, NON_NEUTRAL_CLASSES

AVD_MODEL_ID = "audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim"


class AVDModel:
    """Lazy transformer wrapper returning [arousal, valence, dominance]."""

    def __init__(self, model_id: str = AVD_MODEL_ID, device: str | None = None) -> None:
        from transformers import AutoModelForAudioClassification, AutoFeatureExtractor

        self.extractor = AutoFeatureExtractor.from_pretrained(model_id)
        self.model = AutoModelForAudioClassification.from_pretrained(model_id)
        self.device = device
        if device:
            self.model.to(device)

    def predict_avd(self, wav_path: Path | str) -> list[float]:
        import torch

        audio, sr = sf.read(str(wav_path), dtype="float32", always_2d=False)
        if getattr(audio, "ndim", 1) == 2:
            audio = audio[:, 0]
        inputs = self.extractor(audio, sampling_rate=sr, return_tensors="pt")
        if self.device:
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with torch.no_grad():
            out = self.model(**inputs)
        return out.logits.detach().cpu().numpy().reshape(-1)[:3].astype(float).tolist()


def is_primary_uar_eligible(turn: dict[str, Any]) -> bool:
    requested = str(turn.get("requested_emotion", ""))
    return (
        requested != "neutral"
        and turn.get("fallback") is False
        and str(turn.get("realized_emotion", "")) == requested
    )


def exclusion_counts(turns: list[dict[str, Any]]) -> dict[str, int | float]:
    n_neutral = 0
    n_fallback = 0
    n_mismatch = 0
    total_non_neutral_requested = 0
    for turn in turns:
        requested = str(turn.get("requested_emotion", ""))
        if requested == "neutral":
            n_neutral += 1
            continue
        total_non_neutral_requested += 1
        if turn.get("fallback") is True:
            n_fallback += 1
        elif str(turn.get("realized_emotion", "")) != requested:
            n_mismatch += 1
    return {
        "n_excluded_neutral": n_neutral,
        "n_excluded_fallback": n_fallback,
        "n_excluded_realized_mismatch": n_mismatch,
        "fallback_rate": n_fallback / total_non_neutral_requested if total_non_neutral_requested else 0.0,
    }


def compute_uar(
    turns: list[dict[str, Any]],
    *,
    avd_model: Any,
    calibrator: AVDLogisticCalibrator,
    repo_root: Path | None = None,
) -> dict[str, Any]:
    repo_root = repo_root or Path(".")
    eligible = [turn for turn in turns if is_primary_uar_eligible(turn)]
    y_true: list[str] = []
    y_pred: list[str] = []
    for turn in eligible:
        wav_path = Path(str(turn["wav_path"]))
        if not wav_path.is_absolute():
            wav_path = repo_root / wav_path
        avd = avd_model.predict_avd(wav_path)
        y_true.append(str(turn["requested_emotion"]))
        y_pred.append(calibrator.predict_one(avd))

    recalls: dict[str, float] = {}
    for label in NON_NEUTRAL_CLASSES:
        denom = sum(1 for y in y_true if y == label)
        if denom:
            recalls[label] = sum(1 for yt, yp in zip(y_true, y_pred) if yt == label and yp == label) / denom
    uar = float(np.mean(list(recalls.values()))) if recalls else float("nan")
    counts = exclusion_counts(turns)
    return {
        "uar": uar,
        "per_class_recall": recalls,
        "n_eligible_turns": len(eligible),
        "n_excluded": len(turns) - len(eligible),
        "predicted_counts": dict(Counter(y_pred)),
        **counts,
    }


def compute_bucket_uar(
    dialog_turns: list[list[dict[str, Any]]],
    *,
    avd_model: Any,
    calibrator: AVDLogisticCalibrator,
    repo_root: Path | None = None,
) -> dict[str, Any]:
    """Per-bucket UAR aggregating per-class recall over ALL eligible turns.

    the per-dialog `compute_uar` +
    cross-dialog mean would bias the result by dialog (a dialog with one
    'sad' turn contributes the same as a dialog with 30 'sad' turns) and
    drop classes that are absent from a particular dialog.

    The correct aggregation: flatten all dialogs' eligible turns first,
    then compute per-class recall on the flattened list.
    """
    repo_root = repo_root or Path(".")
    y_true: list[str] = []
    y_pred: list[str] = []
    n_eligible_turns = 0
    total_turns = 0
    bucket_counts = {
        "n_excluded_neutral": 0,
        "n_excluded_fallback": 0,
        "n_excluded_realized_mismatch": 0,
    }
    total_non_neutral_requested = 0
    for turns in dialog_turns:
        total_turns += len(turns)
        counts = exclusion_counts(turns)
        bucket_counts["n_excluded_neutral"] += int(counts["n_excluded_neutral"])
        bucket_counts["n_excluded_fallback"] += int(counts["n_excluded_fallback"])
        bucket_counts["n_excluded_realized_mismatch"] += int(counts["n_excluded_realized_mismatch"])
        total_non_neutral_requested += sum(
            1 for t in turns if str(t.get("requested_emotion", "")) != "neutral"
        )
        for turn in turns:
            if not is_primary_uar_eligible(turn):
                continue
            n_eligible_turns += 1
            wav_path = Path(str(turn["wav_path"]))
            if not wav_path.is_absolute():
                wav_path = repo_root / wav_path
            avd = avd_model.predict_avd(wav_path)
            y_true.append(str(turn["requested_emotion"]))
            y_pred.append(calibrator.predict_one(avd))

    recalls: dict[str, float] = {}
    for label in NON_NEUTRAL_CLASSES:
        denom = sum(1 for y in y_true if y == label)
        if denom:
            recalls[label] = sum(
                1 for yt, yp in zip(y_true, y_pred) if yt == label and yp == label
            ) / denom
    uar = float(np.mean(list(recalls.values()))) if recalls else float("nan")
    fallback_rate = (
        bucket_counts["n_excluded_fallback"] / total_non_neutral_requested
        if total_non_neutral_requested else 0.0
    )
    return {
        "uar": uar,
        "per_class_recall": recalls,
        "n_eligible_turns": n_eligible_turns,
        "n_excluded": total_turns - n_eligible_turns,
        "predicted_counts": dict(Counter(y_pred)),
        "fallback_rate": fallback_rate,
        **bucket_counts,
    }


def build_bucket_uar_row(
    *,
    split: str,
    source_set: str,
    overlap: str,
    snr: str,
    variant: str,
    anon_method: str,
    dialog_turns: list[list[dict[str, Any]]],
    avd_model: Any,
    calibrator: AVDLogisticCalibrator,
    repo_root: Path | None = None,
) -> dict[str, object]:
    """Emit ONE canonical row per bucket."""
    result = compute_bucket_uar(
        dialog_turns, avd_model=avd_model, calibrator=calibrator, repo_root=repo_root,
    )
    return canonical_row(
        dialog_id="",  # bucket-level row, not per-dialog
        split=split,
        source_set=source_set,
        overlap=overlap,
        snr=snr,
        variant=variant,
        anon_method=anon_method,
        metric_name="uar",
        metric_value=result["uar"],
        n_items=result["n_eligible_turns"],
        n_excluded=result["n_excluded"],
        excluded_reason="neutral_or_fallback_or_realized_mismatch",
        source_transcript_kind="ground_truth",
        extra_json=json.dumps(
            {
                k: result[k]
                for k in [
                    "per_class_recall",
                    "n_eligible_turns",
                    "n_excluded_neutral",
                    "n_excluded_fallback",
                    "n_excluded_realized_mismatch",
                    "fallback_rate",
                    "predicted_counts",
                ]
            },
            sort_keys=True,
        ),
    )


def build_uar_row(
    *,
    dialog_id: str,
    split: str,
    source_set: str,
    overlap: str,
    snr: str,
    variant: str,
    anon_method: str,
    turns: list[dict[str, Any]],
    avd_model: Any,
    calibrator: AVDLogisticCalibrator,
    repo_root: Path | None = None,
) -> dict[str, object]:
    result = compute_uar(turns, avd_model=avd_model, calibrator=calibrator, repo_root=repo_root)
    return canonical_row(
        dialog_id=dialog_id,
        split=split,
        source_set=source_set,
        overlap=overlap,
        snr=snr,
        variant=variant,
        anon_method=anon_method,
        metric_name="uar",
        metric_value=result["uar"],
        n_items=result["n_eligible_turns"],
        n_excluded=result["n_excluded"],
        excluded_reason="neutral_or_fallback_or_realized_mismatch",
        source_transcript_kind="ground_truth",
        extra_json=json.dumps(
            {
                k: result[k]
                for k in [
                    "per_class_recall",
                    "n_eligible_turns",
                    "n_excluded_neutral",
                    "n_excluded_fallback",
                    "n_excluded_realized_mismatch",
                    "fallback_rate",
                    "predicted_counts",
                ]
            },
            sort_keys=True,
        ),
    )

def turns_from_manifest(manifest: dict[str, Any]) -> list[dict[str, Any]]:
    return list(manifest.get("turns", []))

