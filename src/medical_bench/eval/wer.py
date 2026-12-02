"""Parakeet ASR WER/CER and clinical-token audit."""

from __future__ import annotations

import json
import re
import string
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from medical_bench.eval import canonical_row

PARAKEET_MODEL_ID = "nvidia/parakeet-tdt-0.6b-v3"
DEFAULT_CLINICAL_TOKEN_PATH = Path("data/processed/eval/clinical_tokens.txt")


class ParakeetASR:
    """Lazy NeMo Parakeet wrapper with chunked ASR for long audio.

    ACI-bench dialogs run > 5 min and would OOM
    single-shot Parakeet. We chunk at 60 s windows + concat, matching the
    pattern from the prior project's `run_metrics.py` (chunked_transcribe).
    """

    DEFAULT_CHUNK_S = 60.0

    def __init__(self, model_id: str = PARAKEET_MODEL_ID,
                 chunk_s: float = DEFAULT_CHUNK_S) -> None:
        import os
        import nemo.collections.asr as nemo_asr

        # EVAL_PARAKEET_NEMO_PATH lets us point NeMo at a pre-downloaded .nemo
        # file on hosts that can't reach huggingface.co.
        local_path = os.environ.get("EVAL_PARAKEET_NEMO_PATH")
        if local_path and os.path.isfile(local_path):
            self.model = nemo_asr.models.ASRModel.restore_from(restore_path=local_path)
        else:
            self.model = nemo_asr.models.ASRModel.from_pretrained(model_name=model_id)
        self.chunk_s = float(chunk_s)

    def _read_audio(self, wav_path: Path | str) -> tuple[Any, int]:
        import soundfile as sf

        audio, sr = sf.read(str(wav_path), dtype="float32", always_2d=False)
        if getattr(audio, "ndim", 1) == 2:
            audio = audio[:, 0]
        return audio, int(sr)

    def transcribe(self, wav_path: Path | str) -> str:
        path = Path(wav_path)
        audio, sr = self._read_audio(path)
        duration_s = len(audio) / float(sr) if sr else 0.0
        if duration_s <= self.chunk_s:
            out = self.model.transcribe([str(path)])
            first = out[0]
            return str(getattr(first, "text", first)).strip()
        # Long audio: tile into 60 s windows (no overlap; ASR is greedy).
        import soundfile as sf
        import tempfile

        n_samples = int(self.chunk_s * sr)
        pieces: list[str] = []
        with tempfile.TemporaryDirectory(prefix="parakeet_chunks_") as tmpdir:
            tmp_root = Path(tmpdir)
            for i, start in enumerate(range(0, len(audio), n_samples)):
                chunk = audio[start:start + n_samples]
                tmp_path = tmp_root / f"chunk_{i:04d}.wav"
                sf.write(str(tmp_path), chunk, sr, subtype="PCM_16")
                out = self.model.transcribe([str(tmp_path)])
                first = out[0]
                pieces.append(str(getattr(first, "text", first)).strip())
        return " ".join(p for p in pieces if p)

    # --- word-level timestamps (for tcpWER) ---
    OVERLAP_S = 5.0  # chunk overlap; words split at hard boundaries get a
                     # second shot inside the next chunk; we de-dup by midpoint.

    def _time_stride_s(self) -> float:
        """Seconds-per-frame for NeMo's start_offset/end_offset → s conversion.

        Per NeMo docs: time_stride = 8 * preprocessor.window_stride (downsampling
        factor for Conformer/FastConformer encoders).
        """
        try:
            ws = float(self.model.cfg.preprocessor.window_stride)
        except Exception:
            ws = 0.01  # NeMo default
        return 8.0 * ws

    def _extract_words(self, hyp: Any, offset_s: float = 0.0) -> list[tuple[str, float, float]]:
        """Pull word-level (word, start_s, end_s) from a NeMo hypothesis.

        Handles multiple shapes seen across NeMo versions:
          - hyp.timestamp / .timestep / .timesteps as the container dict
          - per-word: {'word', 'start', 'end'} (seconds)
                  OR  {'word', 'start_offset', 'end_offset'} (frames; convert via time_stride)
        """
        ts = (
            getattr(hyp, "timestamp", None)
            or getattr(hyp, "timestep", None)
            or getattr(hyp, "timesteps", None)
            or {}
        )
        word_list = ts.get("word") if isinstance(ts, dict) else None
        if not word_list:
            return []
        stride_s = self._time_stride_s()
        out: list[tuple[str, float, float]] = []
        for w in word_list:
            text = str(w.get("word", "") or w.get("token", "")).strip()
            if not text:
                continue
            s = e = None
            if "start" in w and "end" in w:
                try:
                    s = float(w["start"]) + offset_s
                    e = float(w["end"]) + offset_s
                except (TypeError, ValueError):
                    s = e = None
            if s is None and "start_offset" in w and "end_offset" in w:
                try:
                    s = float(w["start_offset"]) * stride_s + offset_s
                    e = float(w["end_offset"]) * stride_s + offset_s
                except (TypeError, ValueError):
                    s = e = None
            if s is None or e is None:
                continue
            out.append((text, s, e))
        return out

    def transcribe_with_word_timestamps(
        self, wav_path: Path | str
    ) -> list[tuple[str, float, float]]:
        """Return [(word, start_s, end_s), ...] in absolute dialog time.

        Long audio is chunked with `OVERLAP_S` of overlap between consecutive
        chunks; each word is kept only if its midpoint lies inside the chunk's
        non-overlap "core" window. This prevents both word loss (hard
        boundaries can split a word) and double-counting (overlap regions
        appear in two chunks).
        """
        path = Path(wav_path)
        audio, sr = self._read_audio(path)
        n = len(audio)
        duration_s = n / float(sr) if sr else 0.0
        # short audio: single transcribe, full timestamps kept as-is
        if duration_s <= self.chunk_s:
            out = self.model.transcribe(
                [str(path)], timestamps=True, return_hypotheses=True
            )
            # RNNT/TDT can return (hyps, all_hyps) when return_hypotheses=True
            if isinstance(out, tuple) and len(out) >= 1:
                out = out[0]
            return self._extract_words(out[0], offset_s=0.0)
        import soundfile as sf
        import tempfile

        if self.OVERLAP_S >= self.chunk_s:
            raise ValueError(
                f"OVERLAP_S ({self.OVERLAP_S}s) must be < chunk_s ({self.chunk_s}s)"
            )
        chunk_samples = int(self.chunk_s * sr)
        overlap_samples = int(self.OVERLAP_S * sr)
        step = max(1, chunk_samples - overlap_samples)
        words: list[tuple[str, float, float]] = []
        with tempfile.TemporaryDirectory(prefix="parakeet_ts_chunks_") as tmpdir:
            tmp_root = Path(tmpdir)
            chunk_idx = 0
            start = 0
            while start < n:
                end = min(n, start + chunk_samples)
                chunk = audio[start:end]
                tmp = tmp_root / f"chunk_{chunk_idx:04d}.wav"
                sf.write(str(tmp), chunk, sr, subtype="PCM_16")
                out = self.model.transcribe(
                    [str(tmp)], timestamps=True, return_hypotheses=True
                )
                if isinstance(out, tuple) and len(out) >= 1:
                    out = out[0]
                chunk_start_s = start / float(sr)
                chunk_words = self._extract_words(out[0], offset_s=chunk_start_s)
                # Core window in absolute time: keep words whose MIDPOINT is
                # inside [core_start, core_end). First chunk: core starts at 0
                # (no leading overlap). Last chunk: core extends to dialog end.
                first = (start == 0)
                last = (end >= n)
                core_start = chunk_start_s if first else chunk_start_s + (overlap_samples / 2.0) / sr
                core_end = end / float(sr) if last else (end / float(sr)) - (overlap_samples / 2.0) / sr
                for w, ws, we in chunk_words:
                    mid = 0.5 * (ws + we)
                    if core_start <= mid < core_end:
                        words.append((w, ws, we))
                if last:
                    break
                start += step
                chunk_idx += 1
        return words


def normalize_for_wer(text: str) -> str:
    table = str.maketrans("", "", string.punctuation)
    return " ".join(text.lower().translate(table).split())


def strict_for_wer(text: str) -> str:
    return " ".join(text.split())


def _levenshtein(a: list[str] | str, b: list[str] | str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        cur = [i]
        for j, cb in enumerate(b, start=1):
            cur.append(
                min(
                    prev[j] + 1,
                    cur[j - 1] + 1,
                    prev[j - 1] + (0 if ca == cb else 1),
                )
            )
        prev = cur
    return prev[-1]


def word_error_rate(reference: str, hypothesis: str) -> float:
    """Word Error Rate via the legacy speechbrain `wer_details_by_utterance`.

    Rev 4: use `num_edits / num_ref_tokens` from the
    legacy return dict (full precision) rather than the legacy `wer_pct`
    field, which is rounded to 2 decimals before return.
    """
    try:
        from medical_bench.eval_legacy.metrics import wer_from_texts

        d = wer_from_texts(reference, hypothesis)
        num_edits = float(d.get("num_edits", 0))
        num_ref = max(1.0, float(d.get("num_ref_tokens", 1)))
        return num_edits / num_ref
    except Exception:
        # jiwer fallback (kept for the unit-test environment that doesn't
        # have speechbrain installed).
        try:
            from jiwer import wer

            return float(wer(reference, hypothesis))
        except ModuleNotFoundError:
            ref = reference.split()
            hyp = hypothesis.split()
            return _levenshtein(ref, hyp) / max(1, len(ref))


def char_error_rate(reference: str, hypothesis: str) -> float:
    try:
        from jiwer import cer

        return float(cer(reference, hypothesis))
    except ModuleNotFoundError:
        return _levenshtein(reference, hypothesis) / max(1, len(reference))


def compute_wer_variants(reference: str, hypothesis: str) -> dict[str, float]:
    return {
        "wer_normalized": word_error_rate(normalize_for_wer(reference), normalize_for_wer(hypothesis)),
        "wer_clinical_strict": word_error_rate(strict_for_wer(reference), strict_for_wer(hypothesis)),
        "cer": char_error_rate(strict_for_wer(reference), strict_for_wer(hypothesis)),
    }


def load_clinical_token_patterns(path: Path | str = DEFAULT_CLINICAL_TOKEN_PATH) -> list[str]:
    p = Path(path)
    if p.is_file():
        return [line.strip() for line in p.read_text().splitlines() if line.strip() and not line.startswith("#")]
    return [
        r"\b\d+/\d+\b",
        r"\b\d+\.\d+\b",
        r"\b\d+-\d+\b",
        r"\b\d+%\b",
        r"\b\+\d+\b",
        r"\bmg(/dL)?\b",
        r"\bmL\b",
        r"\bA1c\b",
        r"\bO2\b",
        r"\bBP\b",
        r"\bECG\b",
        r"\bEKG\b",
        r"\bCBC\b",
    ]


def _clinical_tokens(text: str, patterns: list[str]) -> list[str]:
    tokens: list[str] = []
    for pattern in patterns:
        tokens.extend(match.group(0) for match in re.finditer(pattern, text, flags=re.IGNORECASE))
    return tokens


def clinical_token_audit(
    reference: str,
    hypothesis: str,
    *,
    patterns: list[str] | None = None,
) -> dict[str, Any]:
    patterns = patterns or load_clinical_token_patterns()
    ref_tokens = _clinical_tokens(reference, patterns)
    hyp_tokens = _clinical_tokens(hypothesis, patterns)
    ref_norm = [t.lower() for t in ref_tokens]
    hyp_norm = [t.lower() for t in hyp_tokens]
    distance = _levenshtein(ref_norm, hyp_norm)
    by_token: dict[str, dict[str, int]] = {}
    for token in sorted(set(ref_norm) | set(hyp_norm)):
        by_token[token] = {
            "reference_count": ref_norm.count(token),
            "hypothesis_count": hyp_norm.count(token),
            "absolute_count_delta": abs(ref_norm.count(token) - hyp_norm.count(token)),
        }
    return {
        "reference_clinical_token_count": len(ref_tokens),
        "hypothesis_clinical_token_count": len(hyp_tokens),
        "clinical_token_errors": distance,
        "clinical_token_error_rate": distance / max(1, len(ref_tokens)),
        "by_token": by_token,
    }


@dataclass(frozen=True)
class WERDialogResult:
    hypothesis: str
    variants: dict[str, float]
    clinical_audit: dict[str, Any]


def evaluate_dialog_wer(
    *,
    wav_path: Path | str,
    reference_transcript: str,
    asr: Any,
    clinical_token_patterns: list[str] | None = None,
) -> WERDialogResult:
    hypothesis = asr.transcribe(wav_path)
    return WERDialogResult(
        hypothesis=hypothesis,
        variants=compute_wer_variants(reference_transcript, hypothesis),
        clinical_audit=clinical_token_audit(
            reference_transcript,
            hypothesis,
            patterns=clinical_token_patterns,
        ),
    )


def build_wer_rows(
    *,
    dialog_id: str,
    split: str,
    source_set: str,
    overlap: str,
    snr: str,
    variant: str,
    anon_method: str,
    reference_transcript: str,
    wav_path: Path | str,
    asr: Any,
    clinical_token_patterns: list[str] | None = None,
) -> list[dict[str, object]]:
    result = evaluate_dialog_wer(
        wav_path=wav_path,
        reference_transcript=reference_transcript,
        asr=asr,
        clinical_token_patterns=clinical_token_patterns,
    )
    rows: list[dict[str, object]] = []
    for metric_name, metric_value in result.variants.items():
        rows.append(
            canonical_row(
                dialog_id=dialog_id,
                split=split,
                source_set=source_set,
                overlap=overlap,
                snr=snr,
                variant=variant,
                anon_method=anon_method,
                metric_name=metric_name,
                metric_value=metric_value,
                n_items=len(reference_transcript.split()),
                source_transcript_kind="asr_predicted_post_anon",
                asr_model=PARAKEET_MODEL_ID,
                extra_json=json.dumps(
                    {
                        "hypothesis": result.hypothesis,
                        "clinical_audit": result.clinical_audit,
                    },
                    sort_keys=True,
                ),
            )
        )
    return rows

