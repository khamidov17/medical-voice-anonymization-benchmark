"""ASR -> LLM summary (Claude CLI) -> ROUGE/BERTScore/LLM-judge evaluation."""

from __future__ import annotations

import hashlib
import json
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from medical_bench.eval import canonical_row

SUMMARY_PROMPT_ID = "phase8-summary-v1"
SUMMARY_MODEL = "claude-sonnet"
JUDGE_MODEL = "claude-sonnet"
RUBRIC_VARIANTS = [
    "rubric_v1_strict_facts",
    "rubric_v2_clinical_completeness",
    "rubric_v3_faithfulness",
]


def md5_dialog_order(dialog_id: str) -> str:
    return hashlib.md5(dialog_id.encode()).hexdigest()


def subsample_dialogs(dialogs: list[dict[str, Any]], *, max_per_bucket: int = 200) -> list[dict[str, Any]]:
    by_bucket: dict[tuple[str, str, str, str, str], list[dict[str, Any]]] = {}
    for dialog in dialogs:
        bucket = (
            str(dialog.get("split", "")),
            str(dialog.get("source_set", "")),
            str(dialog.get("overlap", "")),
            str(dialog.get("snr", "")),
            str(dialog.get("variant", "")),
        )
        by_bucket.setdefault(bucket, []).append(dialog)
    selected: list[dict[str, Any]] = []
    for bucket in sorted(by_bucket):
        selected.extend(
            sorted(by_bucket[bucket], key=lambda d: md5_dialog_order(str(d["dialog_id"])))[:max_per_bucket]
        )
    return selected


def run_claude_cli(
    prompt: str,
    *,
    model: str = SUMMARY_MODEL,
    temperature: float = 0.0,
    timeout_s: int = 120,
) -> str:
    cmd = [
        "claude",
        "--model",
        model,
        "--temperature",
        str(temperature),
        "--print",
        prompt,
    ]
    return subprocess.check_output(cmd, text=True, timeout=timeout_s).strip()


def summarize_transcript(transcript: str, *, claude_runner: Any = run_claude_cli) -> str:
    prompt = (
        f"prompt_id={SUMMARY_PROMPT_ID}\n"
        "Create a concise SOAP-like clinical summary from this transcript.\n\n"
        f"{transcript}"
    )
    return str(claude_runner(prompt, model=SUMMARY_MODEL, temperature=0.0))


def judge_summary(
    *,
    reference_summary: str,
    predicted_summary: str,
    rubric_variant: str,
    claude_runner: Any = run_claude_cli,
) -> float:
    prompt = (
        f"prompt_id={SUMMARY_PROMPT_ID}\n"
        f"prompt_variant={rubric_variant}\n"
        "Score the predicted clinical summary against the reference from 0 to 1. "
        "Return only a JSON object with key score.\n\n"
        f"REFERENCE:\n{reference_summary}\n\nPREDICTED:\n{predicted_summary}"
    )
    raw = str(claude_runner(prompt, model=JUDGE_MODEL, temperature=0.0))
    try:
        payload = json.loads(raw)
        return float(payload["score"])
    except Exception:
        return float(raw.strip())


def rouge_l_f1(reference: str, prediction: str) -> float:
    try:
        from rouge_score import rouge_scorer

        scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
        return float(scorer.score(reference, prediction)["rougeL"].fmeasure)
    except ModuleNotFoundError:
        ref = reference.split()
        pred = prediction.split()
        if not ref or not pred:
            return 0.0
        prev = [0] * (len(pred) + 1)
        for token in ref:
            cur = [0]
            for j, other in enumerate(pred, start=1):
                cur.append(prev[j - 1] + 1 if token == other else max(prev[j], cur[j - 1]))
            prev = cur
        lcs = prev[-1]
        precision = lcs / len(pred)
        recall = lcs / len(ref)
        return 2 * precision * recall / max(precision + recall, 1e-12)


def bertscore_f1(reference: str, prediction: str) -> float:
    from bert_score import score

    _, _, f1 = score([prediction], [reference], lang="en", model_type="microsoft/deberta-xlarge-mnli")
    return float(f1[0])


@dataclass(frozen=True)
class SummaryDialogResult:
    transcript: str
    predicted_summary: str
    rouge_l: float
    bertscore_f1: float
    rubric_scores: dict[str, float]


def evaluate_summary_dialog(
    *,
    wav_path: Path | str,
    reference_summary: str,
    asr: Any,
    claude_runner: Any = run_claude_cli,
    bertscore_fn: Any = bertscore_f1,
) -> SummaryDialogResult:
    transcript = asr.transcribe(wav_path)
    predicted_summary = summarize_transcript(transcript, claude_runner=claude_runner)
    rubric_scores = {
        rubric: judge_summary(
            reference_summary=reference_summary,
            predicted_summary=predicted_summary,
            rubric_variant=rubric,
            claude_runner=claude_runner,
        )
        for rubric in RUBRIC_VARIANTS
    }
    return SummaryDialogResult(
        transcript=transcript,
        predicted_summary=predicted_summary,
        rouge_l=rouge_l_f1(reference_summary, predicted_summary),
        bertscore_f1=float(bertscore_fn(reference_summary, predicted_summary)),
        rubric_scores=rubric_scores,
    )


def build_summary_rows(
    *,
    dialog_id: str,
    split: str,
    source_set: str,
    overlap: str,
    snr: str,
    variant: str,
    anon_method: str,
    reference_summary: str,
    wav_path: Path | str,
    asr: Any,
    claude_runner: Any = run_claude_cli,
    bertscore_fn: Any = bertscore_f1,
    sample_policy: str = "md5_dialog_id_up_to_200_per_bucket",
) -> list[dict[str, object]]:
    result = evaluate_summary_dialog(
        wav_path=wav_path,
        reference_summary=reference_summary,
        asr=asr,
        claude_runner=claude_runner,
        bertscore_fn=bertscore_fn,
    )
    base_extra = {
        "transcript": result.transcript,
        "predicted_summary": result.predicted_summary,
        "rubric_scores": result.rubric_scores,
    }
    rows = [
        canonical_row(
            dialog_id=dialog_id,
            split=split,
            source_set=source_set,
            overlap=overlap,
            snr=snr,
            variant=variant,
            anon_method=anon_method,
            metric_name="rouge_l",
            metric_value=result.rouge_l,
            n_items=1,
            prompt_version=SUMMARY_PROMPT_ID,
            source_transcript_kind="asr_predicted_post_anon",
            asr_model="nvidia/parakeet-tdt-0.6b-v3",
            summary_model=SUMMARY_MODEL,
            sample_policy=sample_policy,
            extra_json=json.dumps(base_extra, sort_keys=True),
        ),
        canonical_row(
            dialog_id=dialog_id,
            split=split,
            source_set=source_set,
            overlap=overlap,
            snr=snr,
            variant=variant,
            anon_method=anon_method,
            metric_name="bertscore_f1",
            metric_value=result.bertscore_f1,
            n_items=1,
            prompt_version=SUMMARY_PROMPT_ID,
            source_transcript_kind="asr_predicted_post_anon",
            asr_model="nvidia/parakeet-tdt-0.6b-v3",
            summary_model=SUMMARY_MODEL,
            sample_policy=sample_policy,
            extra_json=json.dumps(base_extra, sort_keys=True),
        ),
    ]
    for rubric, score in result.rubric_scores.items():
        rows.append(
            canonical_row(
                dialog_id=dialog_id,
                split=split,
                source_set=source_set,
                overlap=overlap,
                snr=snr,
                variant=variant,
                anon_method=anon_method,
                metric_name="llm_judge",
                metric_value=score,
                n_items=1,
                prompt_version=SUMMARY_PROMPT_ID,
                prompt_variant=rubric,
                source_transcript_kind="asr_predicted_post_anon",
                asr_model="nvidia/parakeet-tdt-0.6b-v3",
                judge_model=JUDGE_MODEL,
                summary_model=SUMMARY_MODEL,
                sample_policy=sample_policy,
                extra_json=json.dumps(base_extra, sort_keys=True),
            )
        )
    composite_values = [result.rouge_l, result.bertscore_f1, *result.rubric_scores.values()]
    rows.append(
        canonical_row(
            dialog_id=dialog_id,
            split=split,
            source_set=source_set,
            overlap=overlap,
            snr=snr,
            variant=variant,
            anon_method=anon_method,
            metric_name="summary_composite",
            metric_value=sum(composite_values) / len(composite_values),
            n_items=1,
            prompt_version=SUMMARY_PROMPT_ID,
            source_transcript_kind="asr_predicted_post_anon",
            asr_model="nvidia/parakeet-tdt-0.6b-v3",
            judge_model=JUDGE_MODEL,
            summary_model=SUMMARY_MODEL,
            sample_policy=sample_policy,
            extra_json=json.dumps(base_extra, sort_keys=True),
        )
    )
    return rows

