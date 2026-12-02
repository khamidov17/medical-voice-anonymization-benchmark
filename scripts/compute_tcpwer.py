#!/usr/bin/env python
"""Compute MeetEval tcpWER (+cpWER, ORC-WER) for diar_mask anonymized audio.

Per-dialog pipeline (overlap_00 only — single-stream ASR + diar bucketing):

  1. Run Parakeet on the dialog with word-level timestamps.
  2. Reference segments:
       * set_a → manifest.json + gap_samples() for accurate inter-turn timing.
       * set_c → timing.json.turns (sample-accurate start/end + speaker_id).
     Validates that set_c timing is overlap_00 (else aborts).
  3. Hypothesis segments: bucket each ASR word into the diarization segment
     containing its midpoint. Drop boundary outliers.
  4. Normalize text (lowercase + strip punct) per word.
  5. meeteval.wer.tcpwer/cpwer/orcwer with collar=5s.
  6. Emit canonical rows: metric_value, n_items, plus errors / length so
     a downstream corpus-average is computable from sums.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

from medical_bench.eval import CANONICAL_COLUMNS, canonical_row  # noqa: E402
from medical_bench.eval.wer import (  # noqa: E402
    PARAKEET_MODEL_ID,
    ParakeetASR,
    normalize_for_wer,
)
from eval_common import (  # noqa: E402
    infer_anon_method,
    infer_overlap,
    infer_snr,
    infer_source_set,
    infer_variant,
    load_upstream,
)

# Single source of truth for the set_a inter-turn gap (pure module, no torch) — shared
# with eval/reference_rttm.py and scripts/synth_set_a.py so the three can't drift.
from medical_bench.set_a_timing import gap_samples  # noqa: E402


# ---------- reference builders ------------------------------------------------

def _norm_word(text: str) -> str:
    """Normalize one token; returns '' if it becomes empty."""
    return normalize_for_wer(text).strip()


def _norm_join(text: str) -> str:
    """Normalize a whole reference utterance into space-joined tokens."""
    return normalize_for_wer(text)


def build_ref_set_a(
    *,
    dialog_id: str,
    manifest_path: Path,
    upstream_turns: list[dict],
    sample_rate: int,
) -> list[dict]:
    """Reconstruct sample-accurate ref segments for a set_a dialog.

    set_a is a single-speaker-per-turn concat; each pair of adjacent turns is
    separated by `gap_samples(dialog_id, turn["index"], sr)` of silence (gap added
    before every turn except the first, matching scripts/synth_set_a.py).
    """
    if not manifest_path.is_file():
        return []
    manifest = json.loads(manifest_path.read_text())
    manifest_turns = list(manifest.get("turns") or [])
    if not manifest_turns or not upstream_turns:
        return []
    n = min(len(manifest_turns), len(upstream_turns))
    ref: list[dict] = []
    t_sample = 0
    for i in range(n):
        mt = manifest_turns[i]
        idx = int(mt.get("index", i))
        # Map transcript by the manifest turn's own index (not the loop position), so
        # text and gap timing stay consistent even if the manifest is ever non-contiguous.
        ut = upstream_turns[idx] if 0 <= idx < len(upstream_turns) else upstream_turns[i]
        dur_s = float(mt.get("duration_s") or 0.0)
        if dur_s <= 0:
            continue
        dur_samples = int(round(dur_s * sample_rate))
        if i > 0:
            # Seed the gap with the turn's own index field (canonical, matches synth),
            # not the loop position — they coincide for contiguous set_a turns.
            t_sample += gap_samples(dialog_id, idx, sample_rate)
        words = _norm_join(str(ut.get("text") or ""))
        if words:
            ref.append({
                "session_id": dialog_id,
                "speaker": str(mt.get("speaker_id") or ut.get("speaker_id") or f"spk{i}"),
                "start_time": t_sample / float(sample_rate),
                "end_time": (t_sample + dur_samples) / float(sample_rate),
                "words": words,
            })
        t_sample += dur_samples
    return ref


def build_ref_set_c(
    *,
    dialog_id: str,
    timing_path: Path,
    upstream_turns: list[dict],
) -> list[dict]:
    """Sample-accurate ref segments from set_c timing.json.turns.

    Aborts (returns None) if the dialog's overlap ratio is nonzero — this
    pipeline is only valid for overlap_00 (no overlap → single-stream ASR +
    diar bucketing is sound).
    """
    if not timing_path.is_file():
        return []
    t = json.loads(timing_path.read_text())
    for k in ("target_overlap_ratio", "actual_overlap_ratio"):
        v = t.get(k)
        if v is not None and float(v) > 1e-9:
            raise ValueError(
                f"{dialog_id}: timing.json {k}={v} (expected 0 for overlap_00)"
            )
    if int(t.get("overlapped_speech_samples", 0) or 0) != 0:
        raise ValueError(
            f"{dialog_id}: overlapped_speech_samples != 0 (expected 0 for overlap_00)"
        )
    sr = int(t.get("sample_rate") or 0)
    if sr <= 0:
        return []
    turns = list(t.get("turns") or [])
    if not turns or not upstream_turns:
        return []
    ref: list[dict] = []
    for turn in turns:
        idx = int(turn.get("index", -1))
        if idx < 0 or idx >= len(upstream_turns):
            continue
        text = _norm_join(str(upstream_turns[idx].get("text") or ""))
        if not text:
            continue
        ref.append({
            "session_id": dialog_id,
            "speaker": str(turn.get("speaker_id") or f"spk{idx}"),
            "start_time": float(turn.get("start_sample", 0)) / float(sr),
            "end_time": float(turn.get("end_sample", 0)) / float(sr),
            "words": text,
        })
    return ref


# ---------- hypothesis builder ------------------------------------------------

def _load_segments(diar_segments_path: Path) -> list[dict]:
    """Load diarization segments.json produced by run_anon."""
    if not diar_segments_path.is_file():
        return []
    payload = json.loads(diar_segments_path.read_text())
    segs = payload.get("segments") if isinstance(payload, dict) else payload
    return [s for s in (segs or []) if "start_s" in s and "end_s" in s]


def _count_diar_overlap(segs: list[dict]) -> int:
    """Count adjacent segment pairs where successor.start < predecessor.end.

    Predicted diarization can self-overlap even when the SOURCE audio is
    `overlap_00`; this surfaces it so we can audit silent bias.
    """
    overlap = 0
    sorted_segs = sorted(segs, key=lambda s: float(s["start_s"]))
    prev_end = float("-inf")
    for s in sorted_segs:
        st = float(s["start_s"])
        if st < prev_end - 1e-6:
            overlap += 1
        prev_end = max(prev_end, float(s["end_s"]))
    return overlap


def build_hyp_from_words_and_diar(
    *,
    dialog_id: str,
    words: list[tuple[str, float, float]],
    diar_segments: list[dict],
) -> tuple[list[dict], int]:
    """Bucket ASR words into diarization segments by midpoint.

    Returns (hyp_segments, n_dropped_words). Words whose midpoint falls in no
    segment are dropped (and counted, so a silent bucketing drift is visible).
    """
    if not diar_segments:
        return [], 0
    segs = sorted(diar_segments, key=lambda s: float(s["start_s"]))
    buckets: list[list[tuple[str, float, float]]] = [[] for _ in segs]
    n_dropped = 0
    for w, ws, we in words:
        norm = _norm_word(w)
        if not norm:
            continue
        mid = 0.5 * (ws + we)
        matched = False
        for i, seg in enumerate(segs):
            if float(seg["start_s"]) <= mid < float(seg["end_s"]):
                buckets[i].append((norm, ws, we))
                matched = True
                break
        if not matched:
            n_dropped += 1
    hyp: list[dict] = []
    for seg, ws_in_seg in zip(segs, buckets):
        if not ws_in_seg:
            continue
        hyp.append({
            "session_id": dialog_id,
            "speaker": str(seg.get("label") or "spk"),
            "start_time": float(seg["start_s"]),
            "end_time": float(seg["end_s"]),
            "words": " ".join(w for (w, _, _) in ws_in_seg),
        })
    return hyp, n_dropped


# ---------- meeteval call -----------------------------------------------------

def _run_meeteval(reference: list[dict], hypothesis: list[dict], *, collar: float):
    """Return dict {metric_name: result_obj}.

    tcpWER (the requested metric) + cpWER are both bounded: min-permutation over
    the speaker set (trivial for 2 speakers). ORC-WER is intentionally NOT
    computed here: it solves an optimal reference-to-stream assignment whose
    exact solver is combinatorial and blows up (observed: a single many-segment
    dialog pegged CPU for 20+ min with no progress). tcpWER is what we report;
    ORC-WER is not needed and not worth the hang risk.
    """
    from meeteval.io.seglst import SegLST
    import meeteval

    ref = SegLST(reference)
    hyp = SegLST(hypothesis)
    out: dict[str, Any] = {}
    # tcpWER — time-constrained min-permutation (primary metric)
    out["tcp_wer"] = meeteval.wer.tcpwer(reference=ref, hypothesis=hyp, collar=collar)
    # cpWER — min-permutation, no time constraint (bounded; bonus)
    out["cp_wer"] = meeteval.wer.cpwer(reference=ref, hypothesis=hyp)
    return out


def _result_for_dialog(result_obj, dialog_id: str):
    """Per-session result from meeteval.

    meeteval high-level API returns a dict keyed by session_id. Low-level helpers
    can return a single result object. Never silently fall back to a different
    session's result — that would corrupt rows; raise if dialog_id is missing.
    """
    if isinstance(result_obj, dict):
        if dialog_id not in result_obj:
            raise KeyError(
                f"meeteval result missing session_id {dialog_id!r}; "
                f"got keys: {list(result_obj.keys())[:5]}"
            )
        return result_obj[dialog_id]
    return result_obj


def _extract_rate_errors_length(result) -> tuple[float, int, int]:
    """Pull (rate, errors, length) from a meeteval result object."""
    rate = float(getattr(result, "error_rate", 0.0) or 0.0)
    errs = int(getattr(result, "errors", 0) or 0)
    length = int(getattr(result, "length", 0) or 0)
    return rate, errs, length


# ---------- main --------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs-root", type=Path, required=True)
    parser.add_argument("--processed-root", type=Path,
                        default=REPO / "data" / "processed")
    parser.add_argument("--diar-cache-root", type=Path,
                        required=True,
                        help="root of segments.json cache (mirrors run_anon's --diar-cache-root)")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--collar", type=float, default=5.0)
    args = parser.parse_args()
    if args.num_shards < 1:
        parser.error("--num-shards must be >= 1")
    if not (0 <= args.shard_index < args.num_shards):
        parser.error(
            f"--shard-index must be in [0, {args.num_shards}); got {args.shard_index}"
        )

    def _keep_shard(rel: str) -> bool:
        h = int(hashlib.md5(rel.encode()).hexdigest()[:16], 16)
        return (h % args.num_shards) == args.shard_index

    upstream = load_upstream(args.processed_root)
    asr = ParakeetASR()
    rows: list[dict[str, object]] = []
    n_processed = 0
    n_errors = 0
    n_overlap_violations = 0

    for wav_path in sorted(args.inputs_root.glob("**/dialog.wav")):
        rel = str(wav_path.relative_to(args.inputs_root))
        if not _keep_shard(rel):
            continue
        timing_anon_path = wav_path.parent / "timing.json"
        timing_anon = json.loads(timing_anon_path.read_text()) if timing_anon_path.is_file() else {}
        dialog_id = str(timing_anon.get("dialog_id") or wav_path.parent.name.replace("__", "::"))
        source_set = infer_source_set(args.inputs_root, wav_path.parent.relative_to(args.inputs_root).parts)
        rel_dir = wav_path.parent.relative_to(args.inputs_root).parent  # e.g. set_a or set_c/overlap_00
        safe = wav_path.parent.name
        upstream_dialog = upstream.get(dialog_id, {})
        upstream_turns = list(upstream_dialog.get("turns") or [])

        # 1. word-level ASR
        try:
            words = asr.transcribe_with_word_timestamps(wav_path)
        except Exception as e:
            n_errors += 1
            print(f"[asr error] {dialog_id}: {e}", file=sys.stderr)
            continue

        # 2. reference segments
        try:
            if source_set == "set_a":
                manifest_path = args.processed_root / "set_a" / safe / "manifest.json"
                ref_segs = build_ref_set_a(
                    dialog_id=dialog_id, manifest_path=manifest_path,
                    upstream_turns=upstream_turns,
                    sample_rate=int(timing_anon.get("sample_rate") or 24000),
                )
            elif source_set == "primock57":
                # Synthetic primock57 is built exactly like set_a (synth_xtts.py): sequential
                # turn concat with gap_samples() between turns. Same reconstruction; manifest
                # lives flat under processed-root/primock57/<safe>/manifest.json. Reference text
                # is mapped by the manifest turn's `index` into the upstream turn list.
                manifest_path = args.processed_root / "primock57" / safe / "manifest.json"
                ref_segs = build_ref_set_a(
                    dialog_id=dialog_id, manifest_path=manifest_path,
                    upstream_turns=upstream_turns,
                    sample_rate=int(timing_anon.get("sample_rate") or 24000),
                )
            elif source_set == "set_c":
                # processed source for set_c lives at set_c/overlap_00/<safe>/timing.json
                timing_src_path = args.processed_root / "set_c" / "overlap_00" / safe / "timing.json"
                ref_segs = build_ref_set_c(
                    dialog_id=dialog_id, timing_path=timing_src_path,
                    upstream_turns=upstream_turns,
                )
            elif source_set == "set_b":
                # set_b mirrors set_c: source timing at set_b/overlap_00/<safe>/timing.json
                timing_src_path = args.processed_root / "set_b" / "overlap_00" / safe / "timing.json"
                ref_segs = build_ref_set_c(
                    dialog_id=dialog_id, timing_path=timing_src_path,
                    upstream_turns=upstream_turns,
                )
            else:
                ref_segs = []
        except ValueError as e:
            # overlap_00 guard — refuse to compute tcpWER on overlapping data
            n_overlap_violations += 1
            print(f"[overlap violation] {e}", file=sys.stderr)
            continue
        if not ref_segs:
            n_errors += 1
            continue

        # 3. diar segments (cache); fall back to anon-output diar_pred.rttm if present
        diar_segments_path = args.diar_cache_root / rel_dir / safe / "segments.json"
        diar_segments = _load_segments(diar_segments_path)
        if not diar_segments:
            n_errors += 1
            print(f"[no diar] {dialog_id}: {diar_segments_path}", file=sys.stderr)
            continue

        # 4. hypothesis segments via diar bucketing
        hyp_segs, n_dropped_words = build_hyp_from_words_and_diar(
            dialog_id=dialog_id, words=words, diar_segments=diar_segments,
        )
        n_diar_overlap = _count_diar_overlap(diar_segments)
        if not hyp_segs:
            n_errors += 1
            print(f"[empty hyp] {dialog_id}: {len(words)} words, {len(diar_segments)} diar segs", file=sys.stderr)
            continue

        # 5. meeteval — print first dialog's full repr to verify API
        try:
            results = _run_meeteval(ref_segs, hyp_segs, collar=args.collar)
        except Exception as e:
            n_errors += 1
            print(f"[meeteval error] {dialog_id}: {e}", file=sys.stderr)
            continue

        if n_processed == 0:
            for name, ro in results.items():
                print(f"[first dialog result repr] {name}: {repr(ro)[:600]}", file=sys.stderr)

        # 6. emit 3 rows per metric (rate, errors, length) so corpus avg is recoverable
        bucket = dict(
            dialog_id=dialog_id,
            split=str(upstream_dialog.get("split") or ""),
            source_set=source_set,
            overlap=infer_overlap(wav_path.parent.relative_to(args.inputs_root).parts),
            snr=infer_snr(wav_path.parent.relative_to(args.inputs_root).parts),
            variant=infer_variant(args.inputs_root, wav_path.parent.relative_to(args.inputs_root).parts, timing_anon),
            anon_method=infer_anon_method(args.inputs_root, wav_path.parent.relative_to(args.inputs_root).parts, timing_anon),
            asr_model=PARAKEET_MODEL_ID,
            source_transcript_kind="asr_predicted_post_anon",
        )
        for metric_base, result_obj in results.items():
            r = _result_for_dialog(result_obj, dialog_id)
            rate, errs, length = _extract_rate_errors_length(r)
            rows.append(canonical_row(
                **bucket,
                metric_name=metric_base,
                metric_value=rate,
                n_items=length,
                extra_json=json.dumps({
                    "errors": errs,
                    "length": length,
                    "collar_s": args.collar,
                    "n_ref_segments": len(ref_segs),
                    "n_hyp_segments": len(hyp_segs),
                    "n_words": len(words),
                    "n_dropped_words": n_dropped_words,
                    "n_diar_overlap_pairs": n_diar_overlap,
                }, sort_keys=True),
            ))
            rows.append(canonical_row(
                **bucket, metric_name=f"{metric_base}_errors",
                metric_value=float(errs), n_items=length,
            ))
            rows.append(canonical_row(
                **bucket, metric_name=f"{metric_base}_length",
                metric_value=float(length), n_items=length,
            ))
        n_processed += 1

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CANONICAL_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    print(
        f"wrote {len(rows)} rows to {args.output}; processed {n_processed} dialogs; "
        f"errors {n_errors}; overlap_violations {n_overlap_violations}; "
        f"shard {args.shard_index}/{args.num_shards}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
