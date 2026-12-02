#!/usr/bin/env python
"""Phase 7b — build the SYNTHETIC held-out enrollment pool .

Voice-clone each speaker's held-out utterance (utt2) with the SAME TTS stack used to
build the dialogs (CosyVoice3). Per the protocol: prompt speech = the held-out clip (utt2),
text = transcript of that same utt2 → CosyVoice re-renders utt2 synthetically (linguistic
content unchanged = "voice cloning"). This puts the enrollment in the same synthetic
acoustic domain as the dialog target, shrinking the real↔synthetic mismatch the raw
LibriSpeech clip carries.

Consumes data/processed/enroll_pool.json (written by build_enroll_pool.py — it carries
each speaker's chosen held-out clip path + transcript). Run on a GPU box.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
COSY = REPO / "third_party" / "CosyVoice"
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(COSY))
sys.path.insert(0, str(COSY / "third_party" / "Matcha-TTS"))

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch  # noqa: E402
import torchaudio  # noqa: E402

from cosyvoice.cli.cosyvoice import AutoModel  # noqa: E402
from medical_bench.anon.enroll import ENROLL_MIN_TEXT_CHARS  # noqa: E402

MODEL_DIR = COSY / "pretrained_models" / "Fun-CosyVoice3-0.5B"
SYSTEM_PROMPT = "You are a helpful assistant."   # same prefix as Step-1 synth
POOL_SAMPLE_RATE = 22050
TRIM_DB_THRESHOLD = -40.0
TRIM_KEEP_TAIL_MS = 80
# CosyVoice's conv kernel underflows on ultra-short text. We do NOT pad (# the protocol's recipe is "content unchanged" — padding would alter the enrollment). Instead
# we fail that speaker. build_enroll_pool now filters held-out candidates by this SAME
# shared threshold, so in practice the pool never hands us an un-synthesizable utterance.
MIN_TEXT_CHARS = ENROLL_MIN_TEXT_CHARS


class ShortTextError(ValueError):
    """Held-out transcript too short to clone without altering content."""


def _trim_trailing_silence(wav: torch.Tensor, sr: int) -> torch.Tensor:
    if wav.numel() == 0:
        return wav
    mono = wav.abs().mean(dim=0)
    thr = 10 ** (TRIM_DB_THRESHOLD / 20.0)
    above = (mono > thr).nonzero(as_tuple=False)
    if above.numel() == 0:
        return wav
    end = min(int(above[-1].item()) + 1 + int(TRIM_KEEP_TAIL_MS / 1000.0 * sr), wav.shape[-1])
    return wav[..., :end]


def _resample(wav: torch.Tensor, src_sr: int, dst_sr: int) -> torch.Tensor:
    if src_sr == dst_sr:
        return wav
    return torchaudio.functional.resample(wav, src_sr, dst_sr)


def synth_clone(cosy: AutoModel, text: str, prompt_clip: Path) -> torch.Tensor:
    """Clone prompt_clip reading `text` verbatim. Same call shape as Step-1
    (text_frontend=False). Content is NOT altered: too-short text
    raises so the caller fails that speaker instead of padding.
    """
    if len(text.strip()) < MIN_TEXT_CHARS:
        raise ShortTextError(f"held-out transcript too short to clone unchanged: {text!r}")
    prompt_text = f"{SYSTEM_PROMPT}<|endofprompt|>{text}"
    out: torch.Tensor | None = None
    for piece in cosy.inference_zero_shot(
        text, prompt_text, str(prompt_clip), stream=False, text_frontend=False
    ):
        out = piece["tts_speech"]
        break
    if out is None:
        raise RuntimeError(f"cosyvoice returned no audio for {prompt_clip.name}")
    return _trim_trailing_silence(out, cosy.sample_rate)


def main() -> int:
    ap = argparse.ArgumentParser(description="Build synthetic held-out enrollment clips (Phase 7b).")
    ap.add_argument("--enroll-pool", type=Path, default=REPO / "data" / "processed" / "enroll_pool.json")
    ap.add_argument("--out-clips", type=Path, default=REPO / "data" / "enroll_voices_synth")
    ap.add_argument("--sample-rate", type=int, default=POOL_SAMPLE_RATE)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    if not MODEL_DIR.is_dir():
        print(f"CosyVoice model not found: {MODEL_DIR}", file=sys.stderr)
        return 2

    manifest = json.loads(args.enroll_pool.read_text())
    chosen = manifest.get("chosen", [])
    if args.limit:
        chosen = chosen[: args.limit]
    if not chosen:
        print("enroll_pool.json has no chosen speakers — run build_enroll_pool.py first", file=sys.stderr)
        return 2

    args.out_clips.mkdir(parents=True, exist_ok=True)
    print(f"loading {MODEL_DIR.name} ...")
    t0 = time.time()
    # fp16=True enables autocast and casts model weights consistently — needed on GPUs
    # (e.g. L20) where CosyVoice3 loads in bf16 by default, causing Float/BFloat16
    # dtype mismatches when input tensors arrive in fp32.
    cosy = AutoModel(model_dir=str(MODEL_DIR), fp16=True)
    print(f"model loaded in {time.time() - t0:.1f}s")

    synth_records: list[dict] = []
    n_fail = 0
    for entry in chosen:
        spk = entry["speaker_id"]
        prompt_clip = Path(entry["enroll_wav_path"])      # the real held-out clip (utt2)
        text = entry["chosen_text"]                       # transcript of utt2
        utt_id = entry.get("chosen_utt_id")
        out_path = args.out_clips / f"{spk}.wav"
        utt_marker = args.out_clips / f"{spk}.utt"        # provenance: which utt this clip is
        # Resume only if the existing clip is non-empty AND provably from the CURRENT
        # chosen utterance — a stale clip (selection changed) or a 0-byte/aborted clip
        # must be re-cloned, not silently kept.
        if out_path.is_file() and not args.force:
            marker_ok = utt_marker.is_file() and utt_marker.read_text().strip() == str(utt_id)
            try:
                nonempty = out_path.stat().st_size > 44  # > WAV header
            except OSError:
                nonempty = False
            if marker_ok and nonempty:
                synth_records.append({"speaker_id": spk, "enroll_synth_wav_path": str(out_path),
                                      "source_utt_id": utt_id, "skipped": True})
                continue
            print(f"[re-clone] {spk}: existing clip stale/invalid "
                  f"(marker_ok={marker_ok}, nonempty={nonempty})", file=sys.stderr)
        if not prompt_clip.is_file():
            print(f"[FAIL] {spk}: real held-out clip missing at {prompt_clip}", file=sys.stderr)
            n_fail += 1
            continue
        try:
            wav = synth_clone(cosy, text, prompt_clip)
            wav = _resample(wav, cosy.sample_rate, args.sample_rate)
            tmp = out_path.with_suffix(".partial.wav")
            torchaudio.save(str(tmp), wav, args.sample_rate)
            tmp.replace(out_path)
            utt_marker.write_text(str(utt_id) + "\n")     # stamp provenance
            dur = wav.shape[-1] / args.sample_rate
            synth_records.append({
                "speaker_id": spk,
                "enroll_synth_wav_path": str(out_path),
                "source_clip": str(prompt_clip),
                "source_utt_id": utt_id,
                "duration_s": round(dur, 3),
            })
            print(f"[ok] {spk}: cloned {utt_id} ({dur:.1f}s)")
        except Exception as e:
            n_fail += 1
            print(f"[FAIL] {spk}: {e}", file=sys.stderr)

    # A --limit run only covers a slice; writing that over the canonical manifest would
    # drop the other speakers' synth paths from downstream patching. Write a side file.
    manifest_name = ("enroll_synth_manifest.json" if args.limit is None
                     else f"enroll_synth_manifest.limit{args.limit}.json")
    out_manifest = args.out_clips / manifest_name
    out_manifest.write_text(json.dumps(
        {"sample_rate": args.sample_rate, "model": MODEL_DIR.name,
         "limit": args.limit,
         "n_synth": len([r for r in synth_records if not r.get("skipped")]),
         "n_fail": n_fail, "records": synth_records}, indent=2))
    print(f"\nwrote {out_manifest}: {len(synth_records)} clips ({n_fail} failed)")
    if args.limit is not None:
        print(f"NOTE: --limit run — wrote {manifest_name} (NOT the canonical manifest)",
              file=sys.stderr)
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
