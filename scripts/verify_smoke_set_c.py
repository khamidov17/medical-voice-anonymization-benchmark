"""Verify a smoke-rendered Phase 5b Set C subset."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

from medical_bench.emotion.instructions import EMOTION_TO_INSTRUCTION  # noqa: E402
from synth_set_c import REQUIRED_TURN_FIELDS, dialog_dir_name, load_all_upstream  # noqa: E402

PROCESSED = REPO / "data" / "processed"
SET_A = PROCESSED / "set_a"
SET_C = PROCESSED / "set_c_perturn"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def max_internal_silence_ms(path: Path, threshold: float = 10 ** (-40 / 20)) -> float:
    wav, sr = sf.read(path, always_2d=True)
    mono = np.abs(wav).mean(axis=1)
    above = np.flatnonzero(mono > threshold)
    if above.size == 0:
        return len(mono) / sr * 1000.0
    active = mono[int(above[0]) : int(above[-1]) + 1]
    silent = active <= threshold
    if not silent.any():
        return 0.0
    max_run = run = 0
    for is_silent in silent:
        if is_silent:
            run += 1
            max_run = max(max_run, run)
        else:
            run = 0
    return max_run / sr * 1000.0


def verify_manifest(manifest_path: Path, *, require_zero_fallback: bool) -> list[str]:
    errors: list[str] = []
    manifest = json.loads(manifest_path.read_text())
    dialog_dir = dialog_dir_name(manifest["dialog_id"])
    set_a_manifest = json.loads((SET_A / dialog_dir / "manifest.json").read_text())
    set_a_by_idx = {t["index"]: t for t in set_a_manifest["turns"]}

    for turn in manifest.get("turns", []):
        missing = [field for field in REQUIRED_TURN_FIELDS if field not in turn]
        if missing:
            errors.append(f"{manifest_path}: turn {turn.get('index')} missing fields {missing}")
            continue
        req = turn["requested_emotion"]
        realized = turn["realized_emotion"]
        source = turn["source"]
        set_c_wav = REPO / turn["wav_path"]
        set_a_wav = REPO / set_a_by_idx[turn["index"]]["wav_path"]
        if not set_c_wav.is_file():
            errors.append(f"{manifest_path}: missing Set C wav {turn['wav_path']}")
            continue
        # explicitly assert source-specific null/
        # non-null shape on the synth bookkeeping fields so future code
        # changes can't silently regress the schema.
        if source == "set_a_copy":
            if not (req == realized == "neutral" and turn["fallback"] is False and turn["instruction"] is None):
                errors.append(f"{manifest_path}: invalid set_a_copy policy on turn {turn['index']}")
            if any(turn.get(f) is not None for f in ("synth_seconds", "rtf", "pad_used", "n_chunks")):
                errors.append(f"{manifest_path}: set_a_copy expects null synth fields on turn {turn['index']}")
            if sha256(set_c_wav) != sha256(set_a_wav):
                errors.append(f"{manifest_path}: set_a_copy hash mismatch on turn {turn['index']}")
        elif source == "instruct2":
            if not (req != "neutral" and realized == req and turn["fallback"] is False):
                errors.append(f"{manifest_path}: invalid instruct2 policy on turn {turn['index']}")
            if turn["instruction"] != EMOTION_TO_INSTRUCTION[req]:
                errors.append(f"{manifest_path}: instruction mismatch on turn {turn['index']}")
            if turn.get("synth_seconds") is None or turn.get("rtf") is None:
                errors.append(f"{manifest_path}: instruct2 expects non-null synth_seconds/rtf on turn {turn['index']}")
            n_chunks = turn.get("n_chunks")
            if not isinstance(n_chunks, int) or n_chunks < 1:
                errors.append(f"{manifest_path}: instruct2 expects n_chunks >= 1 on turn {turn['index']}")
            # 1500 ms threshold (was 800 ms): clinical-monologue turns with
            # natural pauses ("Let me check your chart. ... Okay, so...") can
            # genuinely span 800-1500 ms of low-amplitude audio between
            # spoken phrases. 1500 ms is the bar where the pause becomes
            # noticeably long and likely indicates a synthesis defect.
            if len(turn["text"]) > 300 and max_internal_silence_ms(set_c_wav) >= 1500:
                errors.append(f"{manifest_path}: long turn {turn['index']} trailing/internal silence >= 1500 ms")
        elif source == "set_a_fallback":
            if not (req != "neutral" and realized == "neutral" and turn["fallback"] is True):
                errors.append(f"{manifest_path}: invalid set_a_fallback policy on turn {turn['index']}")
            if turn["instruction"] != EMOTION_TO_INSTRUCTION[req]:
                errors.append(f"{manifest_path}: fallback instruction mismatch on turn {turn['index']}")
            if any(turn.get(f) is not None for f in ("synth_seconds", "rtf", "pad_used", "n_chunks")):
                errors.append(f"{manifest_path}: set_a_fallback expects null synth fields on turn {turn['index']}")
            if sha256(set_c_wav) != sha256(set_a_wav):
                errors.append(f"{manifest_path}: fallback hash mismatch on turn {turn['index']}")
        else:
            errors.append(f"{manifest_path}: unknown source {source!r} on turn {turn['index']}")
    if require_zero_fallback and manifest.get("n_fallback", 0) != 0:
        errors.append(f"{manifest_path}: smoke fallback count is {manifest.get('n_fallback')}, expected 0")
    return errors


def _manifest_paths(args: argparse.Namespace) -> list[Path]:
    if args.manifest:
        return [Path(p) for p in args.manifest]
    if args.dialog_id:
        return [SET_C / dialog_dir_name(d) / "manifest.json" for d in args.dialog_id]
    return sorted(SET_C.glob("*/manifest.json"))


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify Set C smoke subset.")
    parser.add_argument("--dialog-id", action="append", help="Dialog id to verify; repeatable")
    parser.add_argument("--manifest", action="append", help="Manifest path to verify; repeatable")
    args = parser.parse_args()

    errors: list[str] = []
    manifests = _manifest_paths(args)
    if not manifests:
        print("ERROR: no Set C manifests found")
        return 1
    for manifest_path in manifests:
        if not manifest_path.is_file():
            errors.append(f"missing manifest: {manifest_path}")
            continue
        errors.extend(verify_manifest(manifest_path, require_zero_fallback=True))

    print("=== Phase 5b Set C smoke verify ===")
    print(f"manifests checked: {len(manifests)}")
    if errors:
        print(f"errors: {len(errors)}")
        for err in errors[:50]:
            print(f"  - {err}")
        return 1
    print("status: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
