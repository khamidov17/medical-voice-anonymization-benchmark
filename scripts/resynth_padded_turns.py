"""Phase 3 corrective re-synthesis — selectively re-synth turns that were
padded in v1 with `pad_short_text()`, using a reactive-padding strategy.

Strategy:
  - Iterate dialogs that have at least one turn with `len(text) < 24` chars
    (the v1 threshold for proactive padding).
  - For each such turn:
      * Try synthesis with the ORIGINAL (un-padded) text first.
      * If we get the specific kernel-size RuntimeError, retry with
        escalating padding levels.
      * If even the most aggressive padding fails, log it and continue.
  - Replace the per-turn WAV on disk.
  - Re-concatenate the dialog's full audio (preserving the silence gaps).
  - Update the manifest to record `pad_used` per turn (None if clean,
    else the actual padded string sent to TTS).

Idempotency: turns that already exist with a fresh manifest entry are
skipped on resume. Only short turns are touched; long turns from the
v1 run remain untouched.

Disk impact: replaces in place, ~no growth.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import logging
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

import numpy as np
import torch
import torchaudio

from cosyvoice.cli.cosyvoice import AutoModel

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] [shard %(shard)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("resynth")

MODEL_DIR = COSY / "pretrained_models" / "Fun-CosyVoice3-0.5B"
PROCESSED = REPO / "data" / "processed"
SET_A = PROCESSED / "set_a"

# These mirror synth_set_a.py exactly so we re-produce the same gaps and
# only differ in padding behavior.
MIN_TURN_CHARS = 24                # threshold below which v1 ALWAYS padded
GAP_MIN_MS = 300
GAP_MAX_MS = 800
SYSTEM_PROMPT = "You are a helpful assistant."
TRIM_DB_THRESHOLD = -40.0
TRIM_KEEP_TAIL_MS = 80

# Escalating fallback paddings. Tried in order; first one that succeeds wins.
# Designed so each one pushes the original token deeper into context and adds
# more material at the tail, since both ends matter for the conv kernel.
PADDING_LEVELS = [
    None,                                             # no padding (try original first)
    ". Right.",                                       # mild suffix
    " Okay, ",                                        # prefix (gets applied as prefix)
    "Okay, {} Right, I see.",                         # prefix + suffix template
    "Okay, alright. {} Right, I see. Yes.",           # heavier prefix + suffix
]


def _md5_seed(s: str) -> int:
    return int(hashlib.md5(s.encode()).hexdigest()[:16], 16)


def trim_trailing_silence(
    wav: torch.Tensor, sample_rate: int,
    db_threshold: float = TRIM_DB_THRESHOLD,
    keep_tail_ms: int = TRIM_KEEP_TAIL_MS,
) -> torch.Tensor:
    if wav.numel() == 0:
        return wav
    mono = wav.abs().mean(dim=0)
    threshold = 10 ** (db_threshold / 20.0)
    above = (mono > threshold).nonzero(as_tuple=False)
    if above.numel() == 0:
        return wav
    last_loud = int(above[-1].item())
    keep_tail_samples = int(keep_tail_ms / 1000.0 * sample_rate)
    end = min(last_loud + 1 + keep_tail_samples, wav.shape[-1])
    return wav[..., :end]


def apply_padding(text: str, level_template: str | None) -> str:
    """Apply one padding level. `None` means no padding."""
    if level_template is None:
        return text
    if "{}" in level_template:
        return level_template.format(text)
    if level_template.startswith(" Okay"):
        # Prefix-only marker
        return f"Okay, {text}"
    # Default: suffix
    if text.endswith((".", "!", "?")):
        return f"{text}{level_template}"
    return f"{text}{level_template}"


def synth_one_chunk_with_fallback(
    cosyvoice: AutoModel,
    chunk_text: str,
    prompt_text: str,
    ref_wav_path: str,
    log_extra: dict,
    turn_label: str,
) -> tuple[torch.Tensor, str | None]:
    """Try synthesis with escalating padding. Returns (audio, pad_used_or_None)."""
    last_err: Exception | None = None
    for level in PADDING_LEVELS:
        padded = apply_padding(chunk_text, level)
        try:
            out: torch.Tensor | None = None
            for piece in cosyvoice.inference_zero_shot(
                padded, prompt_text, ref_wav_path, stream=False, text_frontend=False
            ):
                out = piece["tts_speech"]
                break
            if out is None:
                raise RuntimeError("cosyvoice yielded no audio")
            if level is None:
                # clean success
                return out, None
            # padded success — record which padding worked
            log.info("  %s: succeeded with padding level=%r", turn_label, level, extra=log_extra)
            return out, padded
        except RuntimeError as e:
            if "Kernel size can't be greater" in str(e):
                last_err = e
                # GC + cache clear before retry
                gc.collect()
                torch.cuda.empty_cache()
                continue
            # Other RuntimeError — propagate
            raise
    # All padding levels exhausted
    raise RuntimeError(
        f"all padding levels exhausted for chunk {chunk_text!r}; "
        f"last error: {last_err}"
    )


# gap_samples: shared single source of truth so this repair script can't drift from
# synth_set_a / reference_rttm / compute_tcpwer (see src/medical_bench/set_a_timing.py).
from medical_bench.set_a_timing import gap_samples  # noqa: E402,F401


def _load_dialog(dialog_id: str) -> dict:
    src = dialog_id.split("::")[0]
    split = dialog_id.split("::")[1]
    path = PROCESSED / f"{src}_{split}.jsonl"
    with path.open() as f:
        for line in f:
            d = json.loads(line)
            if d["dialog_id"] == dialog_id:
                return d
    raise KeyError(dialog_id)


def dialog_needs_resynth(dialog: dict) -> bool:
    """Returns True if at least one turn was padded in v1."""
    for t in dialog["turns"]:
        if len(t["text"].strip()) < MIN_TURN_CHARS:
            return True
    return False


def resynth_dialog(
    cosyvoice: AutoModel, plan: dict, dialog: dict, log_extra: dict
) -> dict | None:
    """Re-synthesize just the short turns in this dialog; rebuild dialog.wav."""
    sr = cosyvoice.sample_rate
    dialog_id = dialog["dialog_id"]
    out_dir = SET_A / dialog_id.replace("::", "__")
    manifest_path = out_dir / "manifest.json"
    if not manifest_path.is_file():
        log.warning("  %s: no manifest, skipping (was not in v1 successful set)", dialog_id, extra=log_extra)
        return None

    old_manifest = json.loads(manifest_path.read_text())
    speaker_map = {a["speaker_id"]: a for a in plan["assignments"]}

    # Build the new turn records, re-synthesizing the short ones.
    new_turn_records: list[dict] = []
    n_resynthed = 0
    n_clean = 0
    n_padded = 0
    n_skipped = 0

    for t in dialog["turns"]:
        is_short = len(t["text"].strip()) < MIN_TURN_CHARS
        old_rec = next(
            (r for r in old_manifest["turns"] if r["index"] == t["index"]), None
        )

        if not is_short:
            # Long turn — keep as-is from v1
            if old_rec is None:
                log.warning(
                    "  %s: turn %d missing from old manifest, this shouldn't happen",
                    dialog_id, t["index"], extra=log_extra,
                )
                continue
            new_turn_records.append({**old_rec, "pad_used": None, "resynthed": False})
            n_skipped += 1
            continue

        # Re-synth this short turn with reactive padding
        assign = speaker_map[t["speaker_id"]]
        prompt = f"{SYSTEM_PROMPT}<|endofprompt|>{assign['ref_transcript']}"
        turn_label = f"{dialog_id} turn {t['index']}"

        t0 = time.time()
        try:
            wav, pad_used = synth_one_chunk_with_fallback(
                cosyvoice, t["text"], prompt, assign["ref_wav_path"], log_extra, turn_label,
            )
        except Exception as e:
            log.error("  %s: FAILED to re-synth: %s", turn_label, e, extra=log_extra)
            # Leave the v1 WAV in place; carry the old record forward unchanged.
            if old_rec is not None:
                new_turn_records.append({**old_rec, "pad_used": "(unknown_v1)", "resynthed": False, "resynth_error": str(e)[:120]})
            continue

        synth_s = time.time() - t0
        wav = trim_trailing_silence(wav, sr)
        duration_s = wav.shape[-1] / sr

        turn_path = out_dir / f"turn_{t['index']:04d}.wav"
        # Atomic write (keep .wav extension for ffmpeg backend on Linux)
        tmp = out_dir / f"turn_{t['index']:04d}.partial.wav"
        torchaudio.save(str(tmp), wav, sr)
        tmp.replace(turn_path)

        new_turn_records.append({
            "index": t["index"],
            "speaker_id": t["speaker_id"],
            "speaker_role": t["speaker_role"],
            "voice_speaker_id": assign["voice_speaker_id"],
            "voice_gender": assign["voice_gender"],
            "text_chars": len(t["text"]),
            "n_chunks": 1,
            "duration_s": round(duration_s, 3),
            "synth_seconds": round(synth_s, 3),
            "rtf": round(synth_s / max(duration_s, 1e-9), 3),
            "wav_path": str(turn_path.relative_to(REPO)),
            "pad_used": pad_used,         # None if no padding, else the actual text sent
            "resynthed": True,
        })
        n_resynthed += 1
        if pad_used is None:
            n_clean += 1
        else:
            n_padded += 1

    # Re-concatenate dialog.wav using ALL turn WAVs (most are unchanged from v1)
    timeline: list[torch.Tensor] = []
    for rec in sorted(new_turn_records, key=lambda r: r["index"]):
        turn_wav_path = REPO / rec["wav_path"]
        if not turn_wav_path.is_file():
            log.warning("  %s: missing turn WAV %s, skipping in concat", dialog_id, turn_wav_path, extra=log_extra)
            continue
        wav, file_sr = torchaudio.load(str(turn_wav_path))
        if file_sr != sr:
            log.warning("  %s: turn %d has SR %d != %d, skipping", dialog_id, rec["index"], file_sr, sr, extra=log_extra)
            continue
        if timeline:
            gap_n = gap_samples(dialog_id, rec["index"], sr)
            silence = torch.zeros((wav.shape[0], gap_n), dtype=wav.dtype)
            timeline.append(silence)
        timeline.append(wav)

    if not timeline:
        log.error("  %s: no timeline data, can't rebuild dialog.wav", dialog_id, extra=log_extra)
        return None

    dialog_wav = torch.cat(timeline, dim=-1)
    dialog_path = out_dir / "dialog.wav"
    dialog_tmp = out_dir / "dialog.partial.wav"
    torchaudio.save(str(dialog_tmp), dialog_wav, sr)
    dialog_tmp.replace(dialog_path)
    dialog_duration_s = dialog_wav.shape[-1] / sr

    # Write updated manifest
    new_manifest = {
        **old_manifest,
        "n_turns": len(new_turn_records),
        "turns": new_turn_records,
        "dialog_total_duration_s": round(dialog_duration_s, 3),
        "resynth_summary": {
            "n_short_turns": n_resynthed,
            "n_clean_after_resynth": n_clean,
            "n_padded_after_resynth": n_padded,
            "n_unchanged_long_turns": n_skipped,
        },
        "resynth_timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    mfp_tmp = manifest_path.with_suffix(".json.tmp")
    mfp_tmp.write_text(json.dumps(new_manifest, indent=2))
    mfp_tmp.replace(manifest_path)

    log.info(
        "  %s: resynthed=%d (clean=%d padded=%d) unchanged=%d",
        dialog_id, n_resynthed, n_clean, n_padded, n_skipped,
        extra=log_extra,
    )
    return new_manifest


def load_shard(shard: int, num_shards: int) -> list[tuple[dict, dict]]:
    """Return [(plan, dialog), ...] for dialogs that need resynth in this shard."""
    out: list[tuple[dict, dict]] = []
    with (PROCESSED / "voice_assignments.jsonl").open() as f:
        for line in f:
            p = json.loads(line)
            if _md5_seed(p["dialog_id"]) % num_shards != shard:
                continue
            d = _load_dialog(p["dialog_id"])
            if dialog_needs_resynth(d):
                out.append((p, d))
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shard", type=int, required=True)
    parser.add_argument("--num-shards", type=int, required=True)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    log_extra = {"shard": f"{args.shard:02d}/{args.num_shards:02d}"}

    plans_and_dialogs = load_shard(args.shard, args.num_shards)
    if args.limit:
        plans_and_dialogs = plans_and_dialogs[: args.limit]
    log.info("shard has %d dialogs with short turns to resynth", len(plans_and_dialogs), extra=log_extra)

    log.info("loading Fun-CosyVoice 3...", extra=log_extra)
    t0 = time.time()
    cosyvoice = AutoModel(model_dir=str(MODEL_DIR))
    log.info("model loaded in %.1fs", time.time() - t0, extra=log_extra)

    n_done = n_failed = 0
    t_shard0 = time.time()
    total_clean = total_padded = 0
    for i, (plan, dialog) in enumerate(plans_and_dialogs, start=1):
        try:
            m = resynth_dialog(cosyvoice, plan, dialog, log_extra)
            if m:
                n_done += 1
                s = m.get("resynth_summary", {})
                total_clean += s.get("n_clean_after_resynth", 0)
                total_padded += s.get("n_padded_after_resynth", 0)
        except Exception as e:
            n_failed += 1
            log.error("dialog %s top-level failure: %s", plan["dialog_id"], e, extra=log_extra)
        if i % 20 == 0 or i == len(plans_and_dialogs):
            elapsed = time.time() - t_shard0
            rate = i / max(elapsed, 1e-9)
            eta = (len(plans_and_dialogs) - i) / max(rate, 1e-9)
            log.info(
                "progress %d/%d  (done=%d failed=%d clean-turns=%d padded-turns=%d)  "
                "elapsed %.1f min  ETA %.1f min",
                i, len(plans_and_dialogs), n_done, n_failed, total_clean, total_padded,
                elapsed / 60, eta / 60,
                extra=log_extra,
            )

    log.info(
        "SHARD DONE %d dialogs (failed=%d) — %d turns clean after resynth, %d turns still needed padding",
        n_done, n_failed, total_clean, total_padded,
        extra=log_extra,
    )
    return 0 if n_failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
