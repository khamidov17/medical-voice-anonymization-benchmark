#!/usr/bin/env python
"""Compute Phase 8 EER rows from final dialog audio + RTTM."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from medical_bench.eval import CANONICAL_COLUMNS  # noqa: E402
from medical_bench.eval.eer import ECAPAEmbedder, build_eer_rows, embedding_record_from_parts, mean_pool_speaker_embeddings  # noqa: E402
from eval_common import infer_anon_method, infer_overlap, infer_snr, infer_source_set, infer_variant, load_upstream  # noqa: E402


def infer_bucket(path: Path, root: Path, timing: dict, upstream: dict | None) -> dict[str, str]:
    rel = path.parent.relative_to(root).parts
    return {
        "split": str((upstream or {}).get("split") or timing.get("split", "")),
        "source_set": infer_source_set(root, rel),
        "overlap": infer_overlap(rel),
        "snr": infer_snr(rel),
        "variant": infer_variant(root, rel, timing),
    }


def role_by_speaker(dialog: dict) -> dict[str, str]:
    return {str(t.get("speaker_id", "")): str(t.get("speaker_role", "")) for t in dialog.get("turns", [])}


def _resolve_rttm(wav_path: Path, source_set: str, dialog_id: str,
                  inputs_root: Path, processed_root: Path) -> Path | None:
    """Pick the right RTTM file for this bucket.

    Order of preference:
      1. dialog.rttm in the same dir (Set B / C / Phase 7 oracle outputs)
      2. diar_pred.rttm in the same dir (Phase 7 predicted outputs)
      3. processed-root Set B equivalent (Set D shares Set C overlap RTTM)
      4. Set A doesn't have RTTM — return None; caller derives from upstream.
    """
    dialog_rttm = wav_path.parent / "dialog.rttm"
    if dialog_rttm.is_file():
        return dialog_rttm
    diar_pred = wav_path.parent / "diar_pred.rttm"
    if diar_pred.is_file():
        return diar_pred
    # Set D dialogs reuse the Set C / Set B RTTM at the matching overlap_NN
    # (per Phase 6 plan §2 — RTTM is not copied to Set D).
    if source_set == "set_d":
        rel_parts = wav_path.parent.relative_to(inputs_root).parts
        overlap_dir = next((p for p in rel_parts if p.startswith("overlap_")), None)
        if overlap_dir:
            for upstream_set in ("set_c", "set_b"):
                candidate = (processed_root / upstream_set / overlap_dir
                             / wav_path.parent.name / "dialog.rttm")
                if candidate.is_file():
                    return candidate
    # Anonymized diar_mask outputs don't ship RTTM (pipeline only writes RTTM
    # for predicted/target). Fall back to the processed-root source RTTM for
    # set_b/set_c at the matching overlap_NN — same dialog, same speakers.
    if source_set in ("set_b", "set_c"):
        rel_parts = wav_path.parent.relative_to(inputs_root).parts
        overlap_dir = next((p for p in rel_parts if p.startswith("overlap_")), None)
        if overlap_dir:
            candidate = (processed_root / source_set / overlap_dir
                         / wav_path.parent.name / "dialog.rttm")
            if candidate.is_file():
                return candidate
    return None


def _derive_rttm_from_upstream(dialog: dict, processed_root: Path,
                                dialog_id: str) -> Path | None:
    """Build a pseudo-RTTM for Set A from the upstream JSONL + Set A manifest.

    Set A dialogs are single-speaker-per-turn concatenations — we read the
    Set A manifest's per-turn durations + gaps to construct RTTM segments
    on the fly. The derived file lives in the inputs_root cache.
    """
    safe = dialog_id.replace("::", "__")
    cache = processed_root / "set_a" / safe / "dialog.rttm"
    if cache.is_file():
        return cache
    manifest_path = processed_root / "set_a" / safe / "manifest.json"
    if not manifest_path.is_file():
        return None
    try:
        manifest = json.loads(manifest_path.read_text())
    except Exception:
        return None
    # Use timing.json sample-accurate Phase-4-style scheduler? No, we have
    # only per-turn durations in Set A manifest — synthesize sequential
    # turns with no gaps (sufficient for ECAPA pooling).
    rows = []
    t = 0.0
    for turn in manifest.get("turns", []):
        dur = float(turn.get("duration_s", 0.0))
        if dur <= 0:
            continue
        rows.append(f"SPEAKER {dialog_id} 1 {t:.3f} {dur:.3f} <NA> <NA> "
                    f"{turn.get('speaker_id', 'UNK')} <NA> <NA>")
        t += dur
    if not rows:
        return None
    cache.write_text("\n".join(rows) + "\n")
    return cache


def _load_voice_plans(processed_root: Path) -> dict[str, dict]:
    path = processed_root / "voice_assignments.jsonl"
    out: dict[str, dict] = {}
    if not path.is_file():
        return out
    with path.open() as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                out[row["dialog_id"]] = row
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs-root", type=Path, required=True)
    parser.add_argument("--processed-root", type=Path, default=REPO / "data" / "processed")
    parser.add_argument("--output", type=Path, default=REPO / "data" / "processed" / "eval" / "eer_rows.csv")
    parser.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2])
    parser.add_argument("--device", default=None,
                        help="cuda | cpu (default: cuda if torch.cuda.is_available(), else cpu)")
    args = parser.parse_args()

    import os
    import torch
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    # EVAL_ECAPA_MODEL_DIR lets us point speechbrain at a pre-populated local
    # model dir on hosts that can't reach huggingface.co.
    ecapa_dir = os.environ.get("EVAL_ECAPA_MODEL_DIR") or None

    upstream = load_upstream(args.processed_root)
    voice_plans = _load_voice_plans(args.processed_root)
    embedder = ECAPAEmbedder(device=device, model_dir=ecapa_dir)
    records = []
    n_skipped_no_rttm = 0
    first_timing: dict | None = None
    for wav_path in sorted(args.inputs_root.glob("**/dialog.wav")):
        timing_path = wav_path.parent / "timing.json"
        timing = json.loads(timing_path.read_text()) if timing_path.is_file() else {}
        if first_timing is None and timing:
            first_timing = timing
        dialog_id = str(timing.get("dialog_id") or wav_path.parent.name.replace("__", "::"))
        dialog = upstream.get(dialog_id, {})
        bucket = infer_bucket(wav_path, args.inputs_root, timing, dialog)
        # try dialog.rttm → diar_pred.rttm → Set D
        # cross-reference → Set A derived.
        rttm_path = _resolve_rttm(wav_path, bucket["source_set"], dialog_id,
                                   args.inputs_root, args.processed_root)
        if rttm_path is None:
            rttm_path = _derive_rttm_from_upstream(dialog, args.processed_root, dialog_id)
        if rttm_path is None:
            n_skipped_no_rttm += 1
            continue
        roles = role_by_speaker(dialog)
        voice_plan = voice_plans.get(dialog_id)
        for speaker_id, voice_id, role, embedding, active_s in mean_pool_speaker_embeddings(
            wav_path=wav_path,
            rttm_path=rttm_path,
            timing_path=timing_path if timing_path.is_file() else None,
            embedder=embedder,
            voice_plan=voice_plan,
        ):
            records.append(
                embedding_record_from_parts(
                    dialog_id=dialog_id,
                    voice_speaker_id=voice_id,
                    role=role or roles.get(speaker_id, ""),
                    active_duration_s=active_s,
                    embedding=embedding,
                    **bucket,
                )
            )

    # Derive anon_method from the first loaded timing.json (robust even when
    # --inputs-root is a smoke tmp dir whose name doesn't encode the variant).
    anon_method = infer_anon_method(args.inputs_root, (), first_timing)
    rows = build_eer_rows(records, seeds=args.seeds, anon_method=anon_method)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CANONICAL_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    # Smoke instrumentation: surface pair counts so the smoke harness can
    # assert positive AND negative pairs were both mined per bucket.
    n_pos_total = n_neg_total = 0
    buckets_seen: set[tuple[str, ...]] = set()
    for row in rows:
        extra = row.get("extra_json", "")
        if not extra:
            continue
        try:
            ej = json.loads(extra)
        except Exception:
            continue
        if isinstance(ej, dict):
            n_pos_total += int(ej.get("n_positive", 0) or 0)
            n_neg_total += int(ej.get("n_negative", 0) or 0)
        buckets_seen.add((
            str(row.get("source_set", "")), str(row.get("overlap", "")),
            str(row.get("snr", "")), str(row.get("variant", "")),
        ))
    print(
        f"wrote {len(rows)} rows to {args.output}; "
        f"skipped {n_skipped_no_rttm} dialogs (no RTTM); "
        f"anon_method={anon_method}; device={device}; "
        f"buckets={len(buckets_seen)}; n_positive_sum={n_pos_total}; "
        f"n_negative_sum={n_neg_total}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
