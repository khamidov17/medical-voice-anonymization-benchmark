#!/usr/bin/env python
"""Phase 7b — build the REAL held-out enrollment pool.

For each of the 40 voice-pool speakers (all LibriSpeech test-clean), find the prompt
clip's source utterance(s) by transcript match, EXCLUDE them, and pick a held-out
utterance of the same speaker (real enrollment). Writes one clip per
speaker plus a provenance manifest (enroll_pool.json), which build_enroll_synth.py
consumes for the synthetic flavor.

Fails closed: any speaker whose prompt source can't be located, or whose
matched duration is wildly off the prompt clip, lands in enroll_pool.json["unmatched"]
and gets NO clip — never a guessed one.

Run on the GPU box where LibriSpeech test-clean lives (or pass --download).
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from pathlib import Path

import numpy as np
import soundfile as sf

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from medical_bench.anon.enroll import ENROLL_MIN_TEXT_CHARS, choose_enrollment, index_librispeech  # noqa: E402

LIBRI_TEST_CLEAN_URL = "https://www.openslr.org/resources/12/test-clean.tar.gz"
POOL_SAMPLE_RATE = 22050           # match data/ref_voices/*.wav
MIN_ENROLL_SECONDS = 4.0           # plan §3 / preflight
DURATION_TOLERANCE_RATIO = 0.6     # matched source dur should be within ±60% of prompt clip (M2 soft guard)


def _read_audio(path: Path) -> tuple[np.ndarray, int]:
    audio, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    return audio.astype(np.float32, copy=False), int(sr)


def _resample(audio: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    if src_sr == dst_sr:
        return audio
    try:
        import resampy

        return resampy.resample(audio, src_sr, dst_sr).astype(np.float32)
    except ImportError:
        from math import gcd

        from scipy.signal import resample_poly

        g = gcd(src_sr, dst_sr)
        return resample_poly(audio, dst_sr // g, src_sr // g).astype(np.float32)


def _duration_s(path: Path) -> float:
    info = sf.info(str(path))
    return float(info.frames) / float(info.samplerate)


def main() -> int:
    ap = argparse.ArgumentParser(description="Build the real held-out enrollment pool (Phase 7b).")
    ap.add_argument("--voice-pool", type=Path, default=REPO / "data" / "processed" / "voice_pool.json")
    ap.add_argument("--librispeech-root", type=Path, required=True,
                    help="dir containing the test-clean subset, i.e. <root>/test-clean/<spk>/<chap>/...")
    ap.add_argument("--out-clips", type=Path, default=REPO / "data" / "enroll_voices")
    ap.add_argument("--out-manifest", type=Path, default=REPO / "data" / "processed" / "enroll_pool.json")
    ap.add_argument("--sample-rate", type=int, default=POOL_SAMPLE_RATE)
    ap.add_argument("--download", action="store_true",
                    help="download+extract test-clean to --librispeech-root if missing")
    ap.add_argument("--force", action="store_true", help="rewrite clips that already exist")
    args = ap.parse_args()

    subset_root = args.librispeech_root / "test-clean"
    if not subset_root.is_dir():
        if args.download:
            args.librispeech_root.mkdir(parents=True, exist_ok=True)
            tgz = args.librispeech_root / "test-clean.tar.gz"
            print(f"downloading {LIBRI_TEST_CLEAN_URL} -> {tgz}")
            urllib.request.urlretrieve(LIBRI_TEST_CLEAN_URL, tgz)
            import tarfile

            print("extracting...")
            with tarfile.open(tgz) as tf:
                tf.extractall(args.librispeech_root)
            # archive extracts to LibriSpeech/test-clean — normalize to <root>/test-clean
            nested = args.librispeech_root / "LibriSpeech" / "test-clean"
            if nested.is_dir() and not subset_root.is_dir():
                subset_root = nested
        else:
            print(f"test-clean not found at {subset_root} (use --download)", file=sys.stderr)
            return 2

    pool = json.loads(args.voice_pool.read_text())
    voices = pool["voices"]
    print(f"indexing LibriSpeech at {subset_root} ...")
    index = index_librispeech(subset_root)

    args.out_clips.mkdir(parents=True, exist_ok=True)
    chosen: list[dict] = []
    unmatched: list[dict] = []

    for v in voices:
        spk = str(v["speaker_id"])           # voice_pool key IS the LibriSpeech speaker id
        utts = index.get(spk, [])
        # Length-aware retry loop: if pick_heldout selects a too-short audio clip, add
        # it to the exclusion set and retry so we get the longest viable utt2.
        choice = None
        extra_exclude: list[str] = []   # too-short utts from prior attempts
        MAX_RETRIES = 10
        for _attempt in range(MAX_RETRIES):
            try:
                choice = choose_enrollment(
                    utts, v["transcript"], speaker_id=spk,
                    min_text_chars=ENROLL_MIN_TEXT_CHARS,
                    extra_exclude=extra_exclude,
                )
            except ValueError as e:
                unmatched.append({"speaker_id": spk, "reason": str(e), "n_utts": len(utts)})
                print(f"[FAIL-CLOSED] {spk}: {e}")
                break
            if choice is None:
                unmatched.append({"speaker_id": spk, "reason": "prompt source not located", "n_utts": len(utts)})
                print(f"[FAIL-CLOSED] {spk}: prompt source not located among {len(utts)} utts")
                break
            # Pre-check audio duration BEFORE writing the clip
            if not choice.chosen_audio_path.is_file():
                extra_exclude.append(choice.chosen_utt_id)
                choice = None
                continue
            cand_dur = _duration_s(choice.chosen_audio_path)
            if cand_dur >= MIN_ENROLL_SECONDS:
                break   # good clip found
            # Too short — exclude and retry
            extra_exclude.append(choice.chosen_utt_id)
            print(f"[retry {_attempt+1}] {spk}: {choice.chosen_utt_id} is {cand_dur:.1f}s < {MIN_ENROLL_SECONDS}s, re-picking")
            choice = None
        if choice is None:
            if not any(u["speaker_id"] == spk for u in unmatched):
                unmatched.append({"speaker_id": spk, "reason": f"no held-out clip >= {MIN_ENROLL_SECONDS}s after {MAX_RETRIES} retries"})
                print(f"[FAIL-CLOSED] {spk}: exhausted retries")
            continue

        # Duration cross-check: if the matched source utterance's
        # duration is wildly off the prompt clip, the transcript match probably does
        # NOT correspond to the actual prompt audio (e.g. ref clip is a concatenation),
        # so we cannot trust that we excluded the true source. FAIL CLOSED rather than
        # risk handing back the prompt utterance.
        ref_wav = Path(v["ref_wav_path"])
        if not ref_wav.is_file():
            # The M2 duration cross-check is INERT without the prompt clip (its path in
            # voice_pool.json may not exist on this box). Exclusion is still enforced via
            # the transcript match, but warn so the silent no-op is visible.
            print(f"[warn] {spk}: prompt clip {ref_wav} missing — duration cross-check "
                  "skipped (exclusion still enforced via transcript)", file=sys.stderr)
        prompt_dur = _duration_s(ref_wav) if ref_wav.is_file() else None
        src_durs = [_duration_s(u.audio_path) for u in utts if u.utt_id in choice.excluded_utt_ids
                    and u.audio_path.is_file()]
        if prompt_dur and not src_durs:
            # Matched LibriSpeech source wav(s) absent → the cross-check can't run even
            # though the prompt clip is present. Surface the inert guard (exclusion is
            # still enforced via transcript match).
            print(f"[warn] {spk}: matched source wav(s) missing — duration cross-check "
                  "skipped (exclusion still enforced via transcript)", file=sys.stderr)
        if prompt_dur and src_durs:
            ratio = max(src_durs) / prompt_dur
            if not (DURATION_TOLERANCE_RATIO <= ratio <= 1.0 / DURATION_TOLERANCE_RATIO):
                unmatched.append({
                    "speaker_id": spk,
                    "reason": f"source/prompt duration ratio {ratio:.2f} outside tolerance "
                              f"[{DURATION_TOLERANCE_RATIO}, {1.0 / DURATION_TOLERANCE_RATIO:.2f}] "
                              "— prompt source not reliably identified",
                    "matched_utt_ids": choice.excluded_utt_ids,
                })
                print(f"[FAIL-CLOSED] {spk}: duration ratio {ratio:.2f} outside tolerance")
                continue

        out_path = args.out_clips / f"{spk}.wav"
        # Provenance marker: the utt_id the on-disk clip was written from. We MUST rewrite
        # the clip whenever the chosen utterance changes (e.g. a re-run after the exclusion
        # set or seed changed) — otherwise the wav goes stale while chosen_text/chosen_utt_id
        # in the manifest move on, and build_enroll_synth would clone old audio for new text.
        utt_marker = args.out_clips / f"{spk}.utt"
        # "Matches" only if the marker AND a non-empty wav are both present — a corrupt /
        # zero-byte clip from an aborted prior run must be re-written, not trusted.
        try:
            clip_nonempty = out_path.is_file() and out_path.stat().st_size > 44  # > WAV header
        except OSError:
            clip_nonempty = False
        clip_matches = (
            clip_nonempty and utt_marker.is_file()
            and utt_marker.read_text().strip() == choice.chosen_utt_id
        )
        if args.force or not clip_matches:
            audio, sr = _read_audio(choice.chosen_audio_path)
            audio = _resample(audio, sr, args.sample_rate)
            sf.write(str(out_path), audio, args.sample_rate, subtype="PCM_16")
            utt_marker.write_text(choice.chosen_utt_id + "\n")
        try:
            dur = _duration_s(out_path)
        except Exception as e:
            # Defensive: if the clip somehow can't be read, fail this speaker closed
            # rather than abort the whole pool build.
            unmatched.append({"speaker_id": spk, "reason": f"clip unreadable: {e}",
                              "chosen_utt_id": choice.chosen_utt_id})
            out_path.unlink(missing_ok=True)
            print(f"[FAIL-CLOSED] {spk}: clip unreadable: {e}", file=sys.stderr)
            continue
        chosen.append({
            "speaker_id": spk,
            "enroll_wav_path": str(out_path),
            "chosen_utt_id": choice.chosen_utt_id,
            "chosen_chapter_id": choice.chosen_chapter_id,
            "chosen_text": choice.chosen_text,           # needed by build_enroll_synth.py
            "duration_s": round(dur, 3),
            "excluded_utt_ids": choice.excluded_utt_ids,
            "match_method": choice.match_method,
        })
        print(f"[ok] {spk}: {choice.chosen_utt_id} ({choice.match_method}, {dur:.1f}s)")

    manifest = {
        "sample_rate": args.sample_rate,
        "subset": "test-clean",
        "n_speakers": len(voices),
        "n_chosen": len(chosen),
        "n_unmatched": len(unmatched),
        "chosen": chosen,
        "unmatched": unmatched,
    }
    args.out_manifest.parent.mkdir(parents=True, exist_ok=True)
    args.out_manifest.write_text(json.dumps(manifest, indent=2))
    print(f"\nwrote {args.out_manifest}: {len(chosen)} chosen, {len(unmatched)} unmatched")
    if unmatched:
        print("UNMATCHED speakers (no clip written) — resolve before running TSE:", file=sys.stderr)
        for u in unmatched:
            print(f"  {u['speaker_id']}: {u['reason']}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
