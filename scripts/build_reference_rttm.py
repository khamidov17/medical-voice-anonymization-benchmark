#!/usr/bin/env python
"""Phase 8 — materialize canonical reference (ground-truth) RTTMs for DER scoring.

One RTTM per dialog under data/processed/ref_rttm/<set>/.../<file_id>.rttm, with file-id =
the safe dialog id (matches the hypothesis RTTM written by run_diarization.py so dscore
pairs them). Sources per set:
  set_b / set_c : re-stamp the mixer's dialog.rttm.
  set_d         : re-stamp the matching set_c/overlap_NN/<id>/dialog.rttm (noise reuse).
  set_a         : derive from manifest turn durations + the synth_set_a gap function.

Run on the GPU box where the rendered sets live.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import soundfile as sf

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from medical_bench.eval.reference_rttm import derive_set_a_rows, restamp_rttm  # noqa: E402
from medical_bench.overlap.rttm import write_rttm  # noqa: E402


def _safe(dialog_id: str) -> str:
    return dialog_id.replace("::", "__")


def _raw(safe_id: str) -> str:
    return safe_id.replace("__", "::")


def _write_set_a(processed: Path, out_root: Path, force: bool) -> tuple[int, int]:
    n_ok = n_skip = 0
    for manifest_path in sorted((processed / "set_a").glob("*/manifest.json")):
        d = manifest_path.parent
        file_id = d.name
        out = out_root / "set_a" / f"{file_id}.rttm"
        if out.is_file() and not force:
            n_skip += 1
            continue
        m = json.loads(manifest_path.read_text())
        sr = int(m["sample_rate"])
        dur_samples: dict[int, int] = {}
        for turn in m["turns"]:
            wav = REPO / turn["wav_path"]
            if not wav.is_file():
                wav = d / f"turn_{int(turn['index']):04d}.wav"
            dur_samples[int(turn["index"])] = int(sf.info(str(wav)).frames)
        rows = derive_set_a_rows(
            dialog_id=_raw(file_id), file_id=file_id, turns=m["turns"],
            turn_duration_samples=dur_samples, sample_rate=sr,
        )
        out.parent.mkdir(parents=True, exist_ok=True)
        write_rttm(out, rows)
        n_ok += 1
    return n_ok, n_skip


def _restamp_to(src_rttm: Path, file_id: str, out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(restamp_rttm(src_rttm.read_text(), file_id))


def _write_overlap_sets(processed: Path, out_root: Path, force: bool) -> tuple[int, int]:
    n_ok = n_skip = 0
    for src_set in ("set_b", "set_c"):
        for rttm in sorted((processed / src_set).glob("overlap_*/*/dialog.rttm")):
            file_id = rttm.parent.name
            overlap = rttm.parents[1].name
            out = out_root / src_set / overlap / f"{file_id}.rttm"
            if out.is_file() and not force:
                n_skip += 1
                continue
            _restamp_to(rttm, file_id, out)
            n_ok += 1
    return n_ok, n_skip


def _write_set_d(processed: Path, out_root: Path, force: bool) -> tuple[int, int, int]:
    """set_d reuses set_c's overlap RTTM (same timeline). Returns (ok, skip, missing)."""
    n_ok = n_skip = n_missing = 0
    for wav in sorted((processed / "set_d").glob("snr_*/overlap_*/*/dialog.wav")):
        file_id = wav.parent.name
        overlap = wav.parents[1].name
        snr = wav.parents[2].name
        out = out_root / "set_d" / snr / overlap / f"{file_id}.rttm"
        if out.is_file() and not force:
            n_skip += 1
            continue
        src = processed / "set_c" / overlap / file_id / "dialog.rttm"
        if not src.is_file():
            n_missing += 1
            print(f"[MISSING] set_d {snr}/{overlap}/{file_id}: no set_c source rttm at {src}",
                  file=sys.stderr)
            continue
        _restamp_to(src, file_id, out)
        n_ok += 1
    return n_ok, n_skip, n_missing


def main() -> int:
    ap = argparse.ArgumentParser(description="Build canonical reference RTTMs for DER (Phase 8).")
    ap.add_argument("--processed-root", type=Path, default=REPO / "data" / "processed")
    ap.add_argument("--out-root", type=Path, default=REPO / "data" / "processed" / "ref_rttm")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    a_ok, a_skip = _write_set_a(args.processed_root, args.out_root, args.force)
    bc_ok, bc_skip = _write_overlap_sets(args.processed_root, args.out_root, args.force)
    d_ok, d_skip, d_missing = _write_set_d(args.processed_root, args.out_root, args.force)

    print(f"set_a: {a_ok} written, {a_skip} skipped")
    print(f"set_b/c: {bc_ok} written, {bc_skip} skipped")
    print(f"set_d: {d_ok} written, {d_skip} skipped, {d_missing} missing-source")
    return 1 if d_missing else 0


if __name__ == "__main__":
    raise SystemExit(main())
