#!/usr/bin/env python
"""Build trimmed ground-truth reference RTTMs for the SYNTHETIC PriMock57 dialogs (DER).

UNLIKE the REAL primock57 runner (build_ref_rttm_primock57.py, which stamps the
upstream start_s/end_s of the real recordings), the SYNTHETIC primock57 dialogs are
assembled EXACTLY like set_a by scripts/synth_xtts.py:

    pos = 0
    for each manifest turn in order:
        if not first: pos += gap_samples(raw_dialog_id, turn.index, sr)   # synth_xtts.py:342
        lay down turn wav of `duration_s` samples at [pos, pos+dur]
        pos += dur

So the who-spoke-when timeline = manifest turn durations + the SAME deterministic
gaps (medical_bench.set_a_timing.gap_samples) that BUILT the audio. This mirrors
eval/reference_rttm.py:derive_set_a_rows and scripts/eer_vpc/der_tool.py:turn_bounds.

Each per-turn XTTS clip still carries leading silence (synth_xtts.trim_trailing_silence
only strips the TAIL). Counting that padding as speech inflates DER — the documented
set_a bug (der_plan.md §1). FIX: RMS-trim each turn span to its real voiced extent
with detect_voiced_span (-50 dBFS per der_plan.md §1; onset -50ms / offset +80ms),
exactly as der_tool.py does, sourcing the clip from the manifest turn `wav_path`.

Speaker label = voice_speaker_id (DER is label-permutation-invariant; speaker_role
would work too). file-id (RTTM col 2) == safe_id (== anon dir name == DiariZen
sess_name) so ref pairs with the hypothesis RTTM.

Anon preserves timing (verified: anon dialog.wav duration == original to the sample),
so this ONE trimmed reference per dialog scores the original AND every anon variant.

Output: <out-root>/primock57/<safe_id>.rttm  +  <out-root>/uem/all.uem (full-recording)
        and prints the trim_ratio (trimmed/untrimmed speech) sanity number (~0.81).

Usage:
    python scripts/build_ref_rttm_primock57_synth.py \
        --synth-root data/primock57_synth \
        --out-root   outputs/der_synth/ref_rttm \
        --uem-out    outputs/der_synth/uem/all.uem
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

# medical_bench is importable on the server box (set on the command line / PYTHONPATH).
from medical_bench.set_a_timing import gap_samples

THR_DBFS = -50.0   # der_plan.md §1 (NOT der_tool.py's -40 default)
FRAME_MS = 20
HOP_MS = 5
PAD_ON_MS = 50
PAD_OFF_MS = 80


def detect_voiced_span(seg, sr, thr_dbfs=THR_DBFS, frame_ms=FRAME_MS, hop_ms=HOP_MS,
                       pad_on_ms=PAD_ON_MS, pad_off_ms=PAD_OFF_MS):
    """RMS voiced-span trim. Verbatim from scripts/eer_vpc/der_tool.py:15 (thr=-50)."""
    if seg.ndim > 1:
        seg = seg.mean(axis=1)
    seg = np.asarray(seg, dtype=np.float64)
    n = len(seg)
    fl = int(sr * frame_ms / 1000)
    hop = int(sr * hop_ms / 1000)
    thr = 10 ** (thr_dbfs / 20)
    if n < fl:
        return (0, n, False) if np.sqrt(np.mean(seg ** 2) + 1e-20) >= thr else (0, 0, True)
    first = last = None
    for s in range(0, n - fl + 1, hop):
        if np.sqrt(np.mean(seg[s:s + fl] ** 2) + 1e-20) >= thr:
            if first is None:
                first = s
            last = s + fl
    if first is None:
        return (0, 0, True)
    on = max(0, first - int(sr * pad_on_ms / 1000))
    off = min(n, last + int(sr * pad_off_ms / 1000))
    return (0, 0, True) if off - on < int(sr * 0.01) else (on, off, False)


def turn_bounds(manifest: dict):
    """Reconstruct the laid-down synthetic timeline: (sr, raw_id, [(label, start, end, wav_path)])."""
    sr = int(manifest["sample_rate"])
    raw = str(manifest["dialog_id"])  # 'primock57::dayX_...' — gap seed needs the RAW '::' id
    out = []
    pos = 0
    for n, t in enumerate(manifest["turns"]):  # manifest order == lay-down order (synth_xtts.py)
        idx = int(t["index"])
        if n:
            pos += gap_samples(raw, idx, sr)
        dur = int(round(float(t["duration_s"]) * sr))
        label = str(t.get("voice_speaker_id") or t.get("speaker_role"))
        out.append((label, pos, pos + dur, t.get("wav_path")))
        pos += dur
    return sr, raw, out


def _read_span(wav_path, dialog_wav, s, e):
    """Voiced detection source = the per-turn clip (== exactly what was laid into the
    timeline). Fall back to the dialog.wav slice if the turn clip is missing."""
    if wav_path and Path(wav_path).is_file():
        seg, _ = sf.read(wav_path)
        return seg.mean(axis=1) if seg.ndim > 1 else seg
    return dialog_wav[s:e]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--synth-root", type=Path, required=True,
                    help="$REALMED/primock57 (original synthetic dialogs).")
    ap.add_argument("--out-root", type=Path, required=True,
                    help="ref RTTMs -> <out-root>/primock57/<safe_id>.rttm")
    ap.add_argument("--uem-out", type=Path, required=True,
                    help="full-recording UEM -> this path")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    ref_dir = args.out_root / "primock57"
    ref_dir.mkdir(parents=True, exist_ok=True)
    args.uem_out.parent.mkdir(parents=True, exist_ok=True)

    dialogs = sorted(d for d in args.synth_root.iterdir() if (d / "manifest.json").is_file())
    n_ok = n_empty = dropped = 0
    un = tr = 0.0          # total untrimmed / trimmed speech seconds (sanity ratio)
    bad_rows = 0
    uem_lines = []

    for d in dialogs:
        safe_id = d.name  # == anon dir name == DiariZen sess_name
        out = ref_dir / f"{safe_id}.rttm"
        m = json.loads((d / "manifest.json").read_text())
        sr, _raw, bounds = turn_bounds(m)
        dialog_wav, dw_sr = sf.read(d / "dialog.wav")
        dialog_wav = dialog_wav.mean(axis=1) if dialog_wav.ndim > 1 else dialog_wav
        dur_s = len(dialog_wav) / dw_sr

        lines = []
        for label, s, e, wav_path in bounds:
            un += (e - s) / sr
            seg = _read_span(wav_path, dialog_wav, s, e)
            on, off, drop = detect_voiced_span(seg, sr)
            if drop:
                dropped += 1
                continue
            st = (s + on) / sr
            dd = (off - on) / sr
            if dd <= 0:
                bad_rows += 1
                continue
            tr += dd
            lines.append(f"SPEAKER {safe_id} 1 {st:.3f} {dd:.3f} <NA> <NA> {label} <NA> <NA>")

        if not lines:
            n_empty += 1
            print(f"[EMPTY] {safe_id}: no usable turns after trim", file=sys.stderr)
            continue
        if not args.force and out.is_file():
            pass  # overwrite anyway (refs are cheap; keep deterministic)
        out.write_text("\n".join(lines) + "\n")
        uem_lines.append(f"{safe_id} 1 0.000 {dur_s:.3f}")
        n_ok += 1

    args.uem_out.write_text("\n".join(uem_lines) + "\n")
    ratio = (tr / un) if un else float("nan")
    print(f"synth primock57 ref: {n_ok} written, {n_empty} empty, dropped_turns={dropped}, "
          f"bad_rows={bad_rows}, trim_ratio={ratio:.3f} (expect ~0.81)")
    print(f"UEM: {len(uem_lines)} dialogs -> {args.uem_out}")
    return 0 if (n_empty == 0 and bad_rows == 0) else 1


if __name__ == "__main__":
    raise SystemExit(main())
