#!/usr/bin/env python
"""Phase 7b — add enrollment paths to voice_assignments.jsonl.

Adds two fields to every assignment, keyed by voice_speaker_id:
  - enroll_real_wav_path  : the real held-out clip   (build_enroll_pool.py)
  - enroll_synth_wav_path : the synthetic clone      (build_enroll_synth.py)

Does NOT touch voice_pool.json. ref_wav_path
is left unchanged. Idempotent: re-running overwrites the same two fields with the same
values. Speakers missing a clip are reported and skipped (their assignments get no
enroll path, so heldout_* runs for those dialogs must be resolved first).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent


def _load_real_map(enroll_pool: Path) -> dict[str, dict]:
    """spk -> {wav, utt_id} from the real enroll pool."""
    data = json.loads(enroll_pool.read_text())
    return {str(e["speaker_id"]): {"wav": e["enroll_wav_path"], "utt_id": e.get("chosen_utt_id")}
            for e in data.get("chosen", [])}


def _load_synth_map(synth_dir: Path) -> dict[str, dict]:
    """spk -> {wav, utt_id} from the synth manifest (NOT bare is_file()).

    Wiring a synth path by file existence alone would attach a leftover clip from an
    aborted/--limit run. The manifest is the source of truth for which clips were
    actually produced (and for which held-out utterance), so we key off it.
    """
    manifest = synth_dir / "enroll_synth_manifest.json"
    if not manifest.is_file():
        return {}
    data = json.loads(manifest.read_text())
    out: dict[str, dict] = {}
    for r in data.get("records", []):
        wav = r.get("enroll_synth_wav_path")
        if wav:
            out[str(r["speaker_id"])] = {"wav": wav, "utt_id": r.get("source_utt_id")}
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="Patch enroll paths into voice_assignments.jsonl (Phase 7b).")
    ap.add_argument("--voice-assignments", type=Path,
                    default=REPO / "data" / "processed" / "voice_assignments.jsonl")
    ap.add_argument("--enroll-pool", type=Path, default=REPO / "data" / "processed" / "enroll_pool.json")
    ap.add_argument("--synth-dir", type=Path, default=REPO / "data" / "enroll_voices_synth")
    ap.add_argument("--require-synth", action="store_true",
                    help="fail if any matched speaker has no synthetic clip yet")
    args = ap.parse_args()

    real_map = _load_real_map(args.enroll_pool)
    if not real_map:
        print("enroll_pool.json has no chosen speakers", file=sys.stderr)
        return 2
    synth_map = _load_synth_map(args.synth_dir)

    rows: list[dict] = []
    with args.voice_assignments.open() as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))

    n_patched = 0
    missing_real: set[str] = set()
    missing_synth: set[str] = set()
    stale_synth: set[str] = set()
    for row in rows:
        for assign in row.get("assignments", []):
            spk = str(assign.get("voice_speaker_id"))
            # clear stale enroll fields first, so a speaker that is
            # now missing a clip can never silently keep an old (wrong) path that a
            # later heldout_* run would extract against.
            assign.pop("enroll_real_wav_path", None)
            assign.pop("enroll_synth_wav_path", None)
            real = real_map.get(spk)
            if real is None:
                missing_real.add(spk)
                continue
            assign["enroll_real_wav_path"] = real["wav"]
            synth = synth_map.get(spk)
            if synth is None or not Path(synth["wav"]).is_file():
                missing_synth.add(spk)
            elif synth["utt_id"] != real["utt_id"]:
                # Synth clip exists but is from a DIFFERENT held-out utterance than the
                # current real pool — real/synth would disagree; refuse to wire it.
                stale_synth.add(spk)
            else:
                assign["enroll_synth_wav_path"] = synth["wav"]
            n_patched += 1

    tmp = args.voice_assignments.with_suffix(".jsonl.partial")
    with tmp.open("w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    tmp.replace(args.voice_assignments)

    print(f"patched {n_patched} assignments across {len(rows)} dialogs")
    if missing_real:
        print(f"WARNING: {len(missing_real)} speakers have no real held-out clip "
              f"(unmatched in enroll_pool): {sorted(missing_real)}", file=sys.stderr)
    if missing_synth:
        print(f"NOTE: {len(missing_synth)} speakers have no synthetic clip yet "
              f"(run build_enroll_synth.py): {sorted(missing_synth)}", file=sys.stderr)
    if stale_synth:
        print(f"WARNING: {len(stale_synth)} speakers have a synth clip from a DIFFERENT "
              f"held-out utterance than the real pool — NOT wired (re-run build_enroll_synth "
              f"after the pool change): {sorted(stale_synth)}", file=sys.stderr)
    if missing_real:
        return 1
    if args.require_synth and (missing_synth or stale_synth):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
